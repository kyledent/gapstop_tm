res_path='folder_to_process/';
org_path='testing_dir_proc2_mask/';

test_files={'outputs/scores_111.em',...
    'outputs/angles_111.em',...
    'temp/scores_111_1.em',...
    'temp/scores_111_2.em',...
    'temp/angles_111_1.em',...
    'temp/angles_111_2.em',...
    'temp/noise_scores_111_1.em',...
    'temp/noise_scores_111_2.em',...
    'temp/tomo111_bounds.csv'};

eps=1e-7;

all_same=true;
diff_idx_rmse=[];

for t=1:numel(test_files)
    res_name=[res_path test_files{t}];
    org_name=[org_path test_files{t}];
    
    if(contains(res_name,'.em'))
        res=gsg_emread(res_name);
        org=gsg_emread(org_name);
    elseif(contains(res_name,'.csv'))
        res=csvread(res_name);
        org=csvread(org_name);
    else
        error(['Data type of the following file is not supported: ' res_name]);
    end
    
    [is_same,rmse]=compute_rmse(res,org,eps);
    
    if(~is_same)
        diff_idx_rmse=[ diff_idx_rmse; [t rmse]];
        all_same=false;
    end

end

if(all_same)
    disp('All results are the same');
else
    disp('Following files were different:');
    for i=1:size(diff_idx_rmse,1)
        disp(['    ' test_files{diff_idx_rmse(i,1)} ' rmse: ' num2str(diff_idx_rmse(i,2))]);
    end
end







