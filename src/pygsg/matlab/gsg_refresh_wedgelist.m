function o = gsg_refresh_wedgelist(p,o)
%% refresh_wedgelist
% Check if wedgelist is loaded and unchanged. Otherwise, reload wedgelist
% to 'o' struct.
%
% WW 05-2018

%% Check for reading
disp('Reeading wedgelist...');



%% Read wedgelist
o.wedgelist = gsg_wedgelist_read([p.rootdir,o.inputdir,'/',p.wedgelist_name],'compact');

% Calculate and check pixelsize
if ~all([o.wedgelist.pixelsize] == o.wedgelist(1).pixelsize)
    error('ACHTUNG!!! Not all pixelsizes in wedgelist are the same!!!');
end

o.pixelsize = o.wedgelist(1).pixelsize.*p.binning;
o.unbinned_pixelsize = o.wedgelist(1).pixelsize;



    
