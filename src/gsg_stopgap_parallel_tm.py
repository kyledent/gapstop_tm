"""Python port gsg_stopgap_parallel_tm.m

Not yet functional port from matlab to python.
"""

def gsg_stopgap_parallel_tm(p,o,s,f):
    """Perform parallel template matching

    Original: WW 04-2019
    """

    # Initialize volumes and filters
    print(s["nn"], 'Initializing volumes for template matching...')


    # Initialize volume dict
    v = {}

    # Read in tile
    print(s["nn"],'Reading tile...')
    v["tile"] = gsg_read_tm_tiles(p,o,'tomo');

    % Determine cropped size
    c_size = o.c.ce(o.procnum,:) - o.c.cs(o.procnum,:) + 1;

    % Initialize output maps
    v.s_map = ones(c_size,'single')*-2;        % Initialize output CC maps
    v.o_map = zeros(c_size,'int16');        % Initialize output orientation maps


    % Initialize noise map
    if o.noise_corr
        v.n_map = ones(c_size,'single')*-2;        % Initialize output CC maps
    end


    % Prepare tiles
    disp([s.nn,'Preparing tiles...']);
    v = gsg_prepare_tiles_tm(p,f,v);



    %% Perform template matching
    disp([s.nn,'Performing parallel template matching on tomogram ',num2str(p.tomo_num),'...']);
    tot_ang = sum(o.n_ang);



        
    % Loop through angles for each template
    for j = 1:o.n_ang(1)

        %%%%% Prepare template %%%%%

        % Parse angle
        euler = o.ang{1}(:,j)';

        % Rotate volumes
        rot_tmpl = gsg_rotate_vol(o.tmpl{1},euler,[],'linear');
        rot_mask = gsg_rotate_vol(o.mask{1},euler,[],'linear');
        rot_mask(rot_mask < exp(-2)) = 0;   % Cutoff values            


        % Filter rotated template
        rot_tmpl = real(ifftn(fftn(rot_tmpl).*f.tmpl_filt));


        % Pad rotated volumes
        rTmpl =  gsg_pad_volume(rot_tmpl,o.tilesize);
        rMask =  gsg_pad_volume(rot_mask,o.tilesize);


        % Normalize under mask
        rTmpl = gsg_normalize_under_mask(rTmpl,rMask);  


        % Calculate autocorrelation function
        if any(strcmp(s.scoring_fcn,'scf'))
            acf = gsg_autocorrelation(rTmpl,rMask);
            acf = gsg_normalize_under_mask(acf,rMask);
        end



        %%%%% Score match %%%%%

        % Calculate CC
        score_map = gsg_calculate_flcf(rTmpl,rMask,v.conjTile,v.conjTile2);
        clear rTmpl

        % Calculate SCF
        if any(strcmp(s.scoring_fcn,'scf'))
            conjScore = conj(fftn(score_map));
            conjScore2 = conj(fftn(score_map.^2));
            score_map = gsg_calculate_flcf(acf,rMask,conjScore,conjScore2);
        end

        % Un-Fourier crop volume
        %if o.fcrop
        %    score_map = gsg_fourier_uncrop_volume(score_map,o.f_idx_tile,o.tile_bpf);            
        %end

        % Crop score map
        crop_map = score_map(o.c.cs(o.procnum,1):o.c.ce(o.procnum,1),...
                             o.c.cs(o.procnum,2):o.c.ce(o.procnum,2),...
                             o.c.cs(o.procnum,3):o.c.ce(o.procnum,3));
        clear score_map



        %%%%% Find optimal match %%%%%

        % Match
        top_idx = crop_map > v.s_map;          % Find voxels with best scores
        v.s_map(top_idx) = crop_map(top_idx);  % Replace top-scoring voxels
        v.o_map(top_idx) = j;                  % Store angle list index   


        clear crop_map top_idx



        % Calculate noise correlation
        if o.noise_corr
            for k = 1:o.noise_corr

                % Rotate and filter
                rraTmpl = gsg_rotate_vol(o.pr_tmpl{1}{k},euler,[],'linear');
                rraTmpl = real(ifftn(fftn(rraTmpl).*f.tmpl_filt));
                raTmpl = gsg_pad_volume(rraTmpl,o.tilesize);

                % Normalize under mask
                raTmpl = gsg_normalize_under_mask(raTmpl,rMask);  

                % Calculate CC
                noise_map = gsg_calculate_flcf(raTmpl,rMask,v.conjTile,v.conjTile2);
                clear rMask

                % Un-Fourier crop volume
                %if o.fcrop
                 %   noise_map = gsg_fourier_uncrop_volume(noise_map,o.f_idx_tile,o.tile_bpf);
                %end

                % Crop score map
                crop_noise_map = noise_map(o.c.cs(o.procnum,1):o.c.ce(o.procnum,1),...
                                           o.c.cs(o.procnum,2):o.c.ce(o.procnum,2),...
                                           o.c.cs(o.procnum,3):o.c.ce(o.procnum,3));
                clear noise_map

                % Match
                top_idx = crop_noise_map > v.n_map;
                v.n_map(top_idx) = crop_noise_map(top_idx);
                clear crop_noise_map top_idx
            end

        end


    end     % End angle loop







    %% Write outputs
    disp([s.nn,'Matching complete!!! Writing outputs...']);
        
    % Generate names
    s_name = [s.tempdir,p.smap_name,'_',num2str(p.tomo_num),'_',num2str(o.procnum),s.vol_ext];
    o_name = [s.tempdir,p.omap_name,'_',num2str(p.tomo_num),'_',num2str(o.procnum),s.vol_ext];    

    % Write output
    gsg_write_vol(s,o,p.rootdir,s_name,v.s_map);
    gsg_write_vol(s,o,p.rootdir,o_name,v.o_map);

    % Write noise map
    if o.noise_corr
        n_name = [s.tempdir,'noise_',p.smap_name,'_',num2str(p.tomo_num),'_',num2str(o.procnum),s.vol_ext];
        gsg_write_vol(s,o,p.rootdir,n_name,v.n_map);    
    end


        









