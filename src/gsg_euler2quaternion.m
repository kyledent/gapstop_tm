function q = gsg_euler2quaternion(phi,psi,the)
%% There are quternion libraries - can be used instead of this, one
% just have to make sure the results match (the conventions of Eulers is
% the same). scipy rotation can do the trick...
% This is true for all embedded functions here


%% sg_euler2quaternion
% A function to convert a TOM/AV3 style Euler angle set to a quaternion.
% Quaternions are in the JPL format: [x,y,z,w]. The Euler angles follow the
% TOM/AV3 standard of phi-theta-psi, ZXZ rotations.
%
% WW 10-2017

%% Convert!!!

% Generate quaternions for each rotation
q_phi = gsg_axisangle2quaternion([0,0,1],phi);
q_psi = gsg_axisangle2quaternion([0,0,1],psi);
q_the = gsg_axisangle2quaternion([1,0,0],the);

% Compose rotations
q = sg_quaternion_multiply(q_psi,q_the,q_phi);
q = gsg_quaternion_normalize(q);


