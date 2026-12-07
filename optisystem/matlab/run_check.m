function run_check(blockdir, iters)
% RUN_CHECK  Run isac_receiver on exported twin blocks and compare with the truth the exporter
% saved (truth.mat). Writes results/matlab_check.json. Used to show that the MATLAB receiver that
% will process OptiSystem blocks gives the same answer as the Python twin.
%   octave --no-gui --eval "addpath('optisystem/matlab'); run_check('cache/blocks_P+3')"
if nargin < 2, iters = [0 1 2 3]; end
for ii = 1:numel(iters)
tic;
R = isac_receiver(blockdir, struct('nfit', 192, 'iter', iters(ii)));
T = load(fullfile(blockdir, 'truth.mat'));
th_py = unwrap(T.theta_py(:).');
d = R.theta - th_py; d = d - mean(d);
truth = T.vib(:).' + T.laser(:).';
o = struct();
o.iter = iters(ii);
o.blocks = numel(R.theta);
o.seconds = toc;
o.theta_rms_diff_vs_python_mrad = 1e3 * sqrt(mean(d.^2));
o.rel_max_err = max(abs(R.rel(:) - T.rel(:)));
o.dc = R.dc;
% XPM error = trace minus (vibration + laser), with a linear trend removed. This is the quantity
% the kernel is supposed to shrink; a tone fit is not used here because the add/drop step at
% 6 ms leaks into every frequency.
o.xpm_err_raw_mrad = 1e3 * rmsdt(R.theta - truth, R.t);
o.xpm_err_clean_mrad = 1e3 * rmsdt(R.clean - truth, R.t);
% tones after the step (t > 8 ms)
m = R.t > 8e-3;
o.tones_hz = R.tones;
o.tone_raw_mrad = 1e3 * arrayfun(@(f0) toneamp_local(R.theta(m), R.t(m), f0), R.tones);
o.tone_clean_mrad = 1e3 * arrayfun(@(f0) toneamp_local(R.clean(m), R.t(m), f0), R.tones);
o.tone_truth_mrad = 1e3 * arrayfun(@(f0) toneamp_local(truth(m), R.t(m), f0), R.tones);
out{ii} = o;
disp(o);
end
fid = fopen('results/matlab_check.json', 'w'); fprintf(fid, '%s', jsonencode(out)); fclose(fid);
end

function r = rmsdt(x, t)
M = [ones(numel(t), 1), t(:)];
e = x(:) - M * (M \ x(:));
r = sqrt(mean(e.^2));
end

function a = toneamp_local(x, t, f0)
tn = (t - mean(t)) / (max(t) - min(t));
M = [sin(2*pi*f0*t(:)), cos(2*pi*f0*t(:)), ones(numel(t), 1), tn(:), tn(:).^2, tn(:).^3];
c = M \ x(:);
a = hypot(c(1), c(2));
end
