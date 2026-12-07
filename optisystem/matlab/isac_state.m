function idx = isac_state(cmd, varargin)
% ISAC_STATE  Block counter shared by the MATLAB components of one OptiSystem run.
%
%   idx = isac_state('get')        current block index (0, 1, 2, ...)
%   isac_state('next')             advance to the next block (called by isac_probe)
%   isac_state('reset')            back to block 0 (run once before a new simulation)
%   isac_state('dir')              folder where the probe writes its blocks
%
% OptiSystem calls every MATLAB component once per calculation. One calculation is one
% snapshot ("block") of the WDM line, taken once per sensing sample. Running the layout with
% N iterations therefore produces an N-sample sensing trace. The counter lives in a small
% .mat file so that all components (pilot dither, vibration, probe) agree on the block index.
f = fullfile(tempdir, 'isac_state.mat');
switch cmd
    case 'reset'
        idx = 0; save(f, 'idx');
    case 'get'
        if exist(f, 'file'), s = load(f); idx = s.idx; else, idx = 0; save(f, 'idx'); end
    case 'next'
        if exist(f, 'file'), s = load(f); idx = s.idx + 1; else, idx = 1; end
        save(f, 'idx');
    case 'dir'
        idx = fullfile(tempdir, 'isac_blocks');
        if ~exist(idx, 'dir'), mkdir(idx); end
    otherwise
        error('isac_state: unknown command %s', cmd);
end
end
