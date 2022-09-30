function gsg_write_vol(s,o,rootdir,filename,data)
%% write_vol
% Write a volume. Volume format is determined from the settings. For .mrc
% files, pixelsize is taken from the 'o' array.
%
% WW 12-2018

switch s.vol_ext
    
    case '.em'
        
        gsg_emwrite([rootdir,'/',filename],data);
        
    case '.mrc'
        
        if gsg_check_param(o,'pixelsize')
            gsg_mrcwrite([rootdir,'/',filename],data,[],'pixelsize',o.pixelsize);
        else
            gsg_mrcwrite([rootdir,'/',filename],data);
        end
        
end