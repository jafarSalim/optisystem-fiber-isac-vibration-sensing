% ISAC_VIBRATION  OptiSystem MATLAB component (optical in -> optical out).
% Put it between two fibre spans, at the place where the cable is shaken. A vibration strains
% the fibre and adds the same phase phi_v(t) to the whole optical field (every WDM channel).
% Inside one OptiSystem calculation (a ~100 ns block) phi_v is constant, so the component
% multiplies the field by exp(1j*phi_v(t_block)).
%
% Vibration model: a continuous hum plus one decaying knock.
%   Parameter0  hum amplitude        (e.g. 0.020)   [rad]
%   Parameter1  hum frequency        (e.g. 420)     [Hz]
%   Parameter2  knock time           (e.g. 0.035)   [s]   (< 0: no knock)
%   Parameter3  knock amplitude      (e.g. 0.200)   [rad]
%   Parameter4  knock frequency      (e.g. 900)     [Hz]
%   Parameter5  knock decay time     (e.g. 0.004)   [s]
%   Parameter6  sensing sample rate  (e.g. 20e3)    [Hz]
b = isac_state('get');
t = b / Parameter6;
phi = Parameter0 * sin(2*pi*Parameter1*t);
if Parameter2 >= 0 && t >= Parameter2
    tt = t - Parameter2;
    phi = phi + Parameter3 * exp(-tt/Parameter5) * sin(2*pi*Parameter4*tt);
end
OutputPort1 = InputPort1;
if strcmp(InputPort1.TypeSignal, 'Optical')
    for k = 1:numel(InputPort1.Sampled)
        OutputPort1.Sampled(k).Signal = InputPort1.Sampled(k).Signal * exp(1j*phi);
    end
end
