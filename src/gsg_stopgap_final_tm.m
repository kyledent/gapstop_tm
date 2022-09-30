function gsg_stopgap_final_tm(p,s,o)
%% stopgap_final_tm
% Complete template matching run. This involves compiling the scoring map
% and the orientation map. 
%
% WW 01-2019


%% Initialize volumes
disp(['Finalizing template matching for tomo: ',num2str(p.tomo_num),'...']);

% Intialize volumes
s_map = zeros(o.tomo_size,'single');
o_map = zeros(o.tomo_size,'int16');
if gsg_check_param(p,'noise_corr')
    n_map = zeros(o.tomo_size,'single');
end




%% Fill volumes
disp('Compiling final maps...');


% Compile final maps
for i = 1:o.n_cores
    
    % Partial volume names
    s_name = [o.tempdir,p.smap_name,'_',num2str(p.tomo_num),'_',num2str(i),s.vol_ext];
    o_name = [o.tempdir,p.omap_name,'_',num2str(p.tomo_num),'_',num2str(i),s.vol_ext];
    
    % Paste maps    
    s_map(o.c.bs(i,1):o.c.be(i,1),o.c.bs(i,2):o.c.be(i,2),o.c.bs(i,3):o.c.be(i,3)) = gsg_read_vol(s,p.rootdir,s_name);
    o_map(o.c.bs(i,1):o.c.be(i,1),o.c.bs(i,2):o.c.be(i,2),o.c.bs(i,3):o.c.be(i,3)) = gsg_read_vol(s,p.rootdir,o_name);

    if p.noise_corr
        n_name = [o.tempdir,'noise_',p.smap_name,'_',num2str(p.tomo_num),'_',num2str(i),s.vol_ext];
        n_map(o.c.bs(i,1):o.c.be(i,1),o.c.bs(i,2):o.c.be(i,2),o.c.bs(i,3):o.c.be(i,3)) = gsg_read_vol(s,p.rootdir,n_name);
    end
    
end

% Generate noise-compensated scoring map
if p.noise_corr
    
    % Save raw map
    rs_map = s_map; % Raw s_map
    
    % Noise subtraction
    s_map = (s_map-n_map)./(1-n_map);
    
    % Threshold
    s_map = s_map.*(s_map > 0);
    
    
end

% Check for masked regions
if gsg_check_param(p,'tomo_mask_name')
    
    % Read mask
    tomo_mask = gsg_mrcread(p.tomo_mask_name);
    
    % Apply mask
    s_map = s_map.*single(tomo_mask);
    o_map = o_map.*int16(tomo_mask);
    
    
end
%% Write outputs and cleanup
disp('Writing final maps...');

% Generate output names
s_name = [o.outputdir,p.smap_name,'_',num2str(p.tomo_num),s.vol_ext];
o_name = [o.outputdir,p.omap_name,'_',num2str(p.tomo_num),s.vol_ext];


% Write output files
gsg_write_vol(s,o,p.rootdir,s_name,s_map);
gsg_write_vol(s,o,p.rootdir,o_name,o_map);

% Write raw files
if s.write_raw
    if p.noise_corr
        n_name = [o.outputdir,'noise_',p.smap_name,'_',num2str(p.tomo_num),s.vol_ext];
        gsg_write_vol(s,o,p.rootdir,n_name,n_map);        
        rs_name = [o.outputdir,'raw_',p.smap_name,'_',num2str(p.tomo_num),s.vol_ext];
        gsg_write_vol(s,o,p.rootdir,rs_name,rs_map);
    end    
end




disp(['Template matching for tomo: ',num2str(p.tomo_num),' complete!!!!!!!']);




