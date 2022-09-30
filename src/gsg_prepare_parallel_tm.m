function o = gsg_prepare_parallel_tm(p,o,s)
%% 
% Initialize job parameters for parallel template matching.
%
% WW 01-2019



%% Initialize volumes for run
disp('Initialing parameters for parallel template matching...');

% Get tomogram header
header = gsg_read_mrc_header(p.tomo_name);

% Parse tomogram size
o.tomo_size = double([header.nx,header.ny,header.nz]);

% Check for masked regions
if gsg_check_param(p,'tomo_mask_name')
    o = gsg_tm_check_mask(p,o);
elseif isfield(o,'bounds')
    o = rmfield(o,'bounds');
end


%% Generate job parameters

% % Check scoring function
% if sg_check_param(p(idx),'scoring_fcn')
%     o.scoring_fcn = p(idx).scoring_fcn;
% else
%     o.scoring_fcn = 'flcf';
% end

% Determine box sizes
o = gsg_determine_tile_size(p,o,s);

% Get tile coordinates
o = gsg_get_tm_coords(p,o);










