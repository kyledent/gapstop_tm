function [p, o, s, f] = gsg_preprocess(rootdir,param_name,n_cores,random_seed,call_from_python)
%% matlab side preprocessing

%% Initialize

% Intialize settings struct
s = struct();

disp('Initializing...');

% Read parameter file
disp('Reading parameter file...');
p = gsg_update_tm_param(s,rootdir, param_name);

% Read settings
disp('Reading settings...');
s = gsg_get_tm_settings(s,p.rootdir,'tm_settings.txt');



% Initialize struct array to hold objects
o = struct();
o.n_cores = n_cores;

% Parse directories
o = gsg_parse_tm_directories(p,o,s);


 % Initialize required variables
o = gsg_parse_tm_directories(p,o,s);     % Parse iteration directories into the o struct
o = gsg_refresh_wedgelist(p,o);
o = gsg_refresh_templates(p,o,s);        % Read template and mask
o = gsg_prepare_parallel_tm(p,o,s);      % Calcalate coordinates of tiles

% Parse tomogram number
o.tomo_num = num2str(p.tomo_num);


%%%%% Prepare for parallel template matching %%%%%            
%% Initialize
o = gsg_generate_tm_bpf(p,o);             % Generate bandpass filter

% This is here for testing purposes only - the seed should normally be
% generated always on-the-fly
if(nargin==4)
    if(ischar(random_seed))
        rs=dlmread(random_seed);
    else
        rs=random_seed;
    end
    o.rseed=rs;
else
    o = gsg_store_random_seed(o);   
end

o = gsg_initialize_phase_randomization(p,o);  % Generate noise maps
gsg_optimize_fft_wisdom(o.tilesize,'single');    % Optimize fft
    
    
% Initialize filter array
%f = struct();
f = gsg_generate_tm_filters(p,o,s);

if call_from_python
    %% o.wedgelist:
    %% array of structures to structure of arrays (since Matlab's internal
    %% handling of the former is not exposed to python
    wf = fields(o.wedgelist(1));
    for i=1:length(wf)
        o.tmp.(wf{i}) = {o.wedgelist.(wf{i})};
    end
    o.wedgelist = o.tmp
end
