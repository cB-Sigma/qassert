OPENQASM 2.0;
include "qelib1.inc";
qreg q[2];
rx(0.7) q[0];
cx q[0],q[1];
rz(pi/8 + 0.001) q[1];
