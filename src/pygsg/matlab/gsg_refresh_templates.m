function o = gsg_refresh_templates(p,o,s)
%% BT - all the cell inits here are most likely unnecessary

%% refresh_templates
% A function to check for a new template list; if a new one is found,
% templates are reloaded.
%
% WW 03-2019

%% Check check
disp('Loading templates...');

%% Load angles


% Initialize cell arrays
o.ang = cell(1,1);


% Read angles
try
    o.ang{1} = csvread([p.rootdir,o.inputdir,p.anglist_name])';
catch
    error('ACHTUNG!!! Error reading angle list!!!');
end
o.n_ang = size(o.ang{1},2);
   




%% Refresh volumes

% Initialize cell arrays
o.tmpl = cell(1,1);
o.mask = cell(1,1);

% Read templates and masks
        
% Read template
tmpl_name = [o.inputdir,'/',p.tmpl_name];
o.tmpl{1} = gsg_read_vol(s,p.rootdir,tmpl_name);

% Apply symmetry
o.tmpl{1} = gsg_symmetrize_volume(o.tmpl{1},p.symmetry);

% Check for laplacian
if gsg_check_param(p,'apply_laplacian')
    o.tmpl{1} = del2(o.tmpl{1});
end

% Read mask
mask_name = [o.inputdir,'/',p.mask_name];
o.mask{1} = gsg_read_vol(s,p.rootdir,mask_name);




% Check boxsizes
o.tmpl_size = size(o.tmpl{1},1);

if any(size(o.tmpl{1},1)~=o.tmpl_size)
    error(['ACHTUNG!!! Boxsize mismatch for: ',p.tmpl_name,'!!! Boxsize set to: ',num2str(o.tmpl_size),'!!!']);
end
if any(size(o.mask{1},1)~=o.tmpl_size)
    error(['ACHTUNG!!! Boxsize mismatch for: ',p.mask_name,'!!! Boxsize set to: ',num2str(o.tmpl_size),'!!!']);
end


    

