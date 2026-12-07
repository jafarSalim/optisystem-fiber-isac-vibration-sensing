% ISAC_PROBE  OptiSystem MATLAB component (optical in -> optical out, pass-through).
% Put it at the end of the link, in front of the receivers. For every calculation it saves the
% complex WDM field of the block to <tempdir>/isac_blocks/block_NNNNN.mat and advances the block
% counter. The offline receiver isac_receiver.m reads these files.
%   Parameter0  number of blocks after which the counter wraps to 0 (e.g. 1024)
OutputPort1 = InputPort1;
b = isac_state('get');
if strcmp(InputPort1.TypeSignal, 'Optical')
    s = InputPort1.Sampled(1);
    blk.Signal = s.Signal(1, :);                  % first polarisation of the merged WDM signal
    blk.Time = s.Time;
    blk.CentralFrequency = s.CentralFrequency;
    blk.index = b;
    save(fullfile(isac_state('dir'), sprintf('block_%05d.mat', b)), 'blk');
end
if b + 1 >= Parameter0, isac_state('reset'); else, isac_state('next'); end
