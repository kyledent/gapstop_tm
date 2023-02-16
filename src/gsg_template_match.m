function gsg_template_match(rootdir,param_name,n_cores,random_seed)
%% BT - originally there was procnum as a parameter - that was always run
% in parallel, for this minimal case, the this was exchanged for a simple 
% loop


%% stopgap_template_match
% Perform template matching with stopgap.
%
% WW 05-2020

%% preprocess
if nargin == 4
  [p, o, s, f] = gsg_preprocess(rootdir, param_name, n_cores, random_seed);
else
  [p, o, s, f] = gsg_preprocess(rootdir, param_name, n_cores);
end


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



