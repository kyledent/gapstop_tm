import matlab.engine
from gsg_stopgap_parallel_tm import gsg_stopgap_parallel_tm

m = matlab.engine.start_matlab()
p, o, s, f = m.gsg_preprocess(rootdir, param_name, n_core, random_seed, True, nargout=4)

for i in range(n_cores):
    
    o["procnum"] = i;
    s["nn"] = "Node" + str(i) +": "
    
    # Parallel template match
    gsg_stopgap_parallel_tm(p,o,s,f);  

end        

m.gsg_stopgap_final_tm(p,s,o);  

print('Template matching finished!');



