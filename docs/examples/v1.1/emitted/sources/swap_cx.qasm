OPENQASM 2.0;
include "qelib1.inc";
qreg q[66];
cx q[0],q[65];
cx q[65],q[0];
cx q[0],q[65];
