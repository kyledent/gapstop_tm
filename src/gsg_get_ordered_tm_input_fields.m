function ordered_fields = gsg_get_ordered_tm_input_fields()
%% BT: this is just to check that all things are set, so maybe function 
% existence of these columns of pandaframes would be enough

ordered_fields = {'rootdir', 'str';
                  'tempdir', 'str';
                  'tmpl', 'str';
                  'tomo_name', 'str';
                  'tomo_num', 'num';
                  'tomo_mask_name','str';
                  'wedgelist_name', 'str';                  
                  'tmpl_name', 'str';
                  'mask_name', 'str';
                  'symmetry', 'str';
                  'anglist_name', 'str';
                  'tilelist_name', 'str';
                  'smap_name', 'str';
                  'omap_name', 'str';
                  'tmap_name', 'str';
                  'lp_rad', 'num';
                  'lp_sigma', 'num';
                  'hp_rad', 'num';
                  'hp_sigma', 'num';
                  'binning', 'num';
                  'calc_exp', 'boo';
                  'calc_ctf', 'boo';
                  'apply_laplacian','boo';
%                   'scoring_fcn','str';
                  'noise_corr', 'num'};
              

              
