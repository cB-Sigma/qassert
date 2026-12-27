OPENQASM 2.0;
include "qelib1.inc";
qreg q[2];
cu(pi/2,0,pi,0) q[0],q[1];
