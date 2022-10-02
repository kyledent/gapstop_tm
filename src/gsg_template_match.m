function gsg_template_match(rootdir,param_name,n_cores,random_seed)
%% BT - originally there was procnum as a parameter - that was always run
% in parallel, for this minimal case, the this was exchanged for a simple 
% loop


%% stopgap_template_match
% Perform template matching with stopgap.
%
% WW 05-2020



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
f = gsg_generate_tm_filters(p,o,s);

%% Begin big loop
%% BT - this one should be in the future parallelized
for i=1:n_cores       
    
    o.procnum=i;
    s.nn = ['Node',num2str(i),': '];
    
    % Parallel template match
    gsg_stopgap_parallel_tm(p,o,s,f);  

end        

 %%%%% Final template matching %%%%%
        

% Assemble final maps
gsg_stopgap_final_tm(p,s,o);  

disp('Template matching finished!');



