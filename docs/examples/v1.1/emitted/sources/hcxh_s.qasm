OPENQASM 2.0;
include "qelib1.inc";
qreg q[66];
h q[65];
cx q[0],q[65];
h q[65];
s q[3];
