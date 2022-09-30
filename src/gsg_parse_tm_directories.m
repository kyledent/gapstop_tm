function o = gsg_parse_tm_directories(p,o,s)
%% sg_parse_tm_directories
% Parse directories from the param and settings files. The param file takes
% priority. Directories for the iteration are stored in o.
%
% WW 06-2019

%% Directory fields

% Directory fields
d_fields = {'tempdir', 'inputdir', 'outputdir'};

n_dir = numel(d_fields);

%% Parse fields

for i = 1:n_dir
    
    if gsg_check_param(p,d_fields{i})
        o.(d_fields{i}) = p.(d_fields{i});
    else
        o.(d_fields{i}) = s.(d_fields{i});
    end
    
end

