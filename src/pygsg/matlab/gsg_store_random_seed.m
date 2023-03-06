function o = gsg_store_random_seed(o)
%% read_random_seed
% Read a random seed file from the raw directory. 
%
% WW 04-2019

%% Generate seed

disp('Generating random seed !!!');
    
% Generate seed
rng('shuffle');
o.rseed = round(rand(1)*(2^32));

% For testing purposes - the test data were computed with the following
% seed
%o.rseed =455467941;
    



