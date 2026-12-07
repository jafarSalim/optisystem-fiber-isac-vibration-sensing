% ISAC_PILOT_DITHER  OptiSystem MATLAB component (optical in -> optical out).
% Put it on ONE transmitter branch, before the WDM multiplexer. It scales that channel's power
% for the current block, to model what real WDM lines do to neighbours of a sensing channel:
%   * a channel-ID pilot dither:  P(t) = P0 * (1 + m*sin(2*pi*f*t))
%   * an add/drop event:          the channel is off before t_on
% t is the time of the current block: block index / sensing sample rate.
%
% Component parameters (set them in the MATLAB component's "Parameters" tab):
%   Parameter0  m       modulation depth (e.g. 0.04)              [-]
%   Parameter1  f       dither frequency (e.g. 1300)              [Hz]
%   Parameter2  fs      sensing sample rate = block rate (20e3)   [Hz]
%   Parameter3  t_on    channel switched on at this time; < 0 means always on   [s]
m = Parameter0; f = Parameter1; fs = Parameter2; t_on = Parameter3;
b = isac_state('get');
t = b / fs;
rel = 1 + m * sin(2*pi*f*t);
if t_on >= 0 && t < t_on, rel = 0; end
OutputPort1 = InputPort1;
if strcmp(InputPort1.TypeSignal, 'Optical')
    for k = 1:numel(InputPort1.Sampled)
        OutputPort1.Sampled(k).Signal = InputPort1.Sampled(k).Signal * sqrt(rel);
    end
    if isfield(InputPort1, 'Noise')
        for k = 1:numel(InputPort1.Noise)
            OutputPort1.Noise(k).Signal = InputPort1.Noise(k).Signal * rel;   % noise is stored as power
        end
    end
end
