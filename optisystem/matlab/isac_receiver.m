function R = isac_receiver(blockdir, P)
% ISAC_RECEIVER  Offline sensing receiver for the blocks written by isac_probe (OptiSystem) or
% by experiments/e3_export_for_matlab.py (the Python twin). Works in MATLAB and GNU Octave, no toolboxes.
%
%   R = isac_receiver(blockdir, P)
%
% For every block and every WDM channel: down-conversion, chromatic-dispersion compensation,
% root-raised-cosine matched filter, timing (sampling phase with the smallest decision error),
% blind 4th-power phase, 16-QAM decisions, decision-directed phase. The pi/2 ambiguity between
% blocks is resolved after the kernel fit, with the predicted slow XPM.
% The sensing trace is the block phase of the centre channel. The slow XPM written by the
% neighbours' power changes is cancelled with a kernel learnt from intra-block fluctuations
% (the same method as isacfiber/dsp.py), so no quiet calibration period is needed.
%
% P (struct, all optional):  baud 32e9, spacing 50e9, n_ch 5, rolloff 0.1, D 17 [ps/nm/km],
%   Lkm 800, lam 1550e-9, fs_sense 20e3, L 420, bin 8, ridge 1e-3, nfit 256 (blocks used to fit),
%   iter 3 (decision refits with the predicted fast XPM), tones [420 1300 2150] (to report)
%
% R: theta (raw trace), clean, pred, rel (n_ch x B), dc (kernel DC gains), h (kernel), t,
%    tone_raw / tone_clean (amplitudes at P.tones over the whole trace), tones
if nargin < 2, P = struct(); end
P = defaults(P, struct('baud', 32e9, 'spacing', 50e9, 'n_ch', 5, 'rolloff', 0.1, 'D', 17, ...
    'Lkm', 800, 'lam', 1550e-9, 'fs_sense', 20e3, 'L', 420, 'bin', 8, 'ridge', 1e-3, ...
    'nfit', 256, 'iter', 3, 'tones', [420 1300 2150]));
files = dir(fullfile(blockdir, 'block_*.mat'));
B = numel(files);
assert(B > 0, 'no block_*.mat files in %s', blockdir);
K = P.n_ch; kc = floor(K/2) + 1;
c0 = 299792458;
pts = qam16();

theta = zeros(1, B); rel = zeros(K, B); tim = [];
A = cell(1, B); PHI = cell(1, B); Yc = cell(1, B);
for b = 1:B
    s = load(fullfile(blockdir, files(b).name)); blk = s.blk;
    E = blk.Signal(:).';
    n = numel(E);
    dt = blk.Time(2) - blk.Time(1); fs = 1/dt;
    sps = round(fs / P.baud);
    t = (0:n-1) * dt;
    f = [0:ceil(n/2)-1, -floor(n/2):-1] * fs / n;
    beta2 = -P.D * 1e-6 * P.lam^2 / (2*pi*c0);
    Hrrc = rrc(f, P.baud, P.rolloff);
    Ablk = zeros(K, n/sps);
    for k = 1:K
        fk = (k - kc) * P.spacing;
        % dispersion compensated around the channel's absolute frequency offset: this also
        % removes its walk-off, so every channel's symbols line up in transmitter time
        Hcd = exp(-1j * beta2/2 * (2*pi*(f + fk)).^2 * P.Lkm * 1e3) .* exp(1j * beta2/2 * (2*pi*fk)^2 * P.Lkm * 1e3);
        X = fft(E .* exp(-2j*pi*fk*t)) .* Hcd .* Hrrc;
        x = ifft(X);
        % timing: the sampling phase with the smallest decision error (16-QAM, roll-off 0.1 has
        % almost no power peak at the symbol centre, so a power criterion is not enough)
        if b == 1 || k > numel(tim)
            best = 1; be = inf;
            for o = 1:sps
                yo = x(o:sps:end); yo = yo / sqrt(mean(abs(yo).^2));
                zo = yo * exp(-1j * angle(-mean(yo.^4)) / 4);
                e = mean(abs(zo - decide(zo, pts)).^2);
                if e < be, be = e; best = o; end
            end
            tim(k) = best;
        end
        y = x(tim(k):sps:end);
        g = sqrt(mean(abs(y).^2));
        rel(k, b) = g^2;                               % received power, normalised later
        y = y / g;
        % blind 4th-power phase (modulo pi/2), decisions, data-aided refinement. The pi/2
        % ambiguity is resolved after the kernel fit (below); nothing before that depends on it
        th4 = angle(-mean(y.^4)) / 4;
        a = decide(y * exp(-1j*th4), pts);
        th = angle(sum(y .* conj(a) * exp(-1j*th4))) + th4;
        Ablk(k, :) = a;
        if k == kc
            theta(b) = th;
            PHI{b} = angle(y .* conj(a) * exp(-1j*th));
            Yc{b} = y;
        end
    end
    A{b} = Ablk;
end
% relative power of every channel: received power over its median (a channel that is
% switched off reads ~0)
for k = 1:K
    rel(k, :) = rel(k, :) / median(rel(k, rel(k, :) > 0.25 * max(rel(k, :))));
end
rel(rel < 0.05) = 0;

% ----- self-calibrating XPM kernel (intra-block fluctuations only)
fitb = round(linspace(1, B, min(B, P.nfit)));
h = fitkernel(A, PHI, rel, fitb, P);
% At +3 dBm the fast XPM (~0.1 rad rms) pushes 16-QAM decisions towards the rotated point, so
% the measured phase under-reads the XPM and the first fit gives about half the true gain.
% Refit with centre-channel decisions taken after removing the predicted fast XPM (P.iter
% passes; each pass moves the gains closer, 3 is the default, see results/matlab_check.json).
for it = 1:P.iter
    for b = 1:B
        pf = fastpred(h, A{b}, rel(:, b)); pf = pf - mean(pf);
        y = Yc{b};
        a = decide(y .* exp(-1j * (theta(b) + pf)), pts);
        th = angle(sum(y .* conj(a) .* exp(-1j * pf)));
        A{b}(kc, :) = a;
        theta(b) = th;
        PHI{b} = angle(y .* conj(a) * exp(-1j * th));
    end
    h = fitkernel(A, PHI, rel, fitb, P);
end
dc = sum(h, 2).';

% ----- pi/2 ambiguity, resolved with the predicted slow XPM: a neighbour switching on can move
% the phase by more than pi/4 between two blocks (0.76 rad at +3 dBm here), which a plain
% nearest-quadrant rule mistakes for a pi/2 cycle slip
pred = dc * rel;
for b = 2:B
    expect = theta(b-1) + pred(b) - pred(b-1);
    theta(b) = theta(b) + round((expect - theta(b)) / (pi/2)) * (pi/2);
end
clean = theta - pred;
tt = (0:B-1) / P.fs_sense;
R = struct('theta', theta, 'clean', clean, 'pred', pred, 'rel', rel, 'dc', dc, 'h', h, 't', tt);
R.tone_raw = arrayfun(@(f0) toneamp(theta, tt, f0), P.tones);
R.tone_clean = arrayfun(@(f0) toneamp(clean, tt, f0), P.tones);
R.tones = P.tones;
end

% ------------------------------------------------------------------ helpers
function h = fitkernel(A, PHI, rel, fitb, P)
% ridge least squares on circular cross-correlations (normal equations, binned taps)
K = size(rel, 1); L = P.L; lags = -L:L; nl = numel(lags);
Rm = zeros(K*nl); rv = zeros(K*nl, 1);
for b = fitb
    Pk = feats(A{b}, rel(:, b));
    phi = PHI{b} - mean(PHI{b});
    N = numel(phi);
    D = repmat(lags(:), 1, nl) - repmat(lags, nl, 1);
    for k = 1:K
        cr = cxcorr(phi, Pk(k, :));
        rv((k-1)*nl + (1:nl)) = rv((k-1)*nl + (1:nl)) + cr(mod(lags, N) + 1).';
        for k2 = k:K
            c = cxcorr(Pk(k2, :), Pk(k, :));
            blkm = c(mod(D, N) + 1);
            Rm((k-1)*nl + (1:nl), (k2-1)*nl + (1:nl)) = Rm((k-1)*nl + (1:nl), (k2-1)*nl + (1:nl)) + blkm;
            if k2 ~= k
                Rm((k2-1)*nl + (1:nl), (k-1)*nl + (1:nl)) = Rm((k2-1)*nl + (1:nl), (k-1)*nl + (1:nl)) + blkm.';
            end
        end
    end
end
jb = floor((0:nl-1) / P.bin); nb = max(jb) + 1;
S1 = zeros(nl, nb); S1(sub2ind(size(S1), 1:nl, jb + 1)) = 1;
S = kron(eye(K), S1);
Rb = S.' * Rm * S; rb = S.' * rv;
hb = (Rb + P.ridge * trace(Rb) / size(Rb, 1) * eye(size(Rb))) \ rb;
h = reshape(S * hb, nl, K).';
end

function Pk = feats(Ab, relb)
% zero-mean instantaneous power of every channel, scaled by its relative launch power
Pk = abs(Ab).^2 .* repmat(relb(:), 1, size(Ab, 2));
Pk = Pk - repmat(mean(Pk, 2), 1, size(Pk, 2));
end

function pf = fastpred(h, Ab, relb)
% per-symbol XPM/SPM phase of the sensing channel predicted by the kernel
[K, nl] = size(h); L = (nl - 1) / 2;
Pk = feats(Ab, relb); N = size(Pk, 2);
pf = zeros(1, N);
for k = 1:K
    hk = zeros(1, N); hk(mod(-L:L, N) + 1) = h(k, :);
    pf = pf + real(ifft(fft(Pk(k, :)) .* fft(hk)));
end
end

function P = defaults(P, D)
fn = fieldnames(D);
for i = 1:numel(fn)
    if ~isfield(P, fn{i}), P.(fn{i}) = D.(fn{i}); end
end
end

function pts = qam16()
[re, im] = meshgrid([-3 -1 1 3], [-3 -1 1 3]);
pts = re(:).' + 1j * im(:).';
pts = pts / sqrt(mean(abs(pts).^2));
end

function a = decide(y, pts)
[~, i] = min(abs(repmat(y(:), 1, numel(pts)) - repmat(pts, numel(y), 1)), [], 2);
a = pts(i);
end

function H = rrc(f, baud, beta)
T = 1/baud; af = abs(f);
f1 = (1-beta)/(2*T); f2 = (1+beta)/(2*T);
H = zeros(size(f));
H(af <= f1) = 1;
m = af > f1 & af <= f2;
H(m) = sqrt(0.5 * (1 + cos(pi*T/beta * (af(m) - f1))));
end

function r = cxcorr(x, y)
% r(l+1) = sum_n x(n) * y(n-l), circular
r = real(ifft(fft(x) .* conj(fft(y))));
end

function a = toneamp(x, t, f0)
% least-squares amplitude of a sinusoid at f0 next to a cubic trend (laser drift)
tn = (t - mean(t)) / (max(t) - min(t));
M = [sin(2*pi*f0*t(:)), cos(2*pi*f0*t(:)), ones(numel(t), 1), tn(:), tn(:).^2, tn(:).^3];
c = M \ x(:);
a = hypot(c(1), c(2));
end
