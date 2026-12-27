OPENQASM 2.0;
include "qelib1.inc";
qreg q[4];
h q[0];
c3x q[1],q[2],q[3],q[0];
h q[0];
