function p = gsg_update_tm_param(s,rootdir, param_name)
% TODO: unused s?
%% update_tm_param
% Update STOPGAP Template Matching parameter file. At the start, the
% parameter file is reloaded; if an index is given, that one is updated to
% show completion.
%
% WW 01-2019

%% Reload parameter


% Read parameter file
if exist([rootdir,'/',param_name],'file')
    try
        p = gsg_read_tm_param(rootdir,param_name);
    catch
        error(['Achtung!!!! Error reading parameter file: ',param_name]);
    end
else
    error(['Achtung!!! ',param_name,' does not exist!!!']);
end



