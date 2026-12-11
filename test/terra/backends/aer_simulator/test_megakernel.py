from ddt import ddt
from qiskit import QuantumCircuit
from qiskit.compiler import transpile
from test.terra.backends.simulator_test_case import SimulatorTestCase, supported_methods

@ddt
class TestMegakernel(SimulatorTestCase):
    @supported_methods(["statevector"])
    def test_megakernel(self, method, device):
        shots = 4000
        circ = QuantumCircuit(6, 6)
        circ.h(0)
        for qubit in range(1, 6):
            circ.cx(0, qubit)
            circ.rz(0.3 * qubit, qubit)
            circ.h(qubit)
        circ.measure(0, 0)

        backend = self.backend(method=method, device=device)
        backend_mk = self.backend(method=method, device=device, megakernel_enable=True)
        circ = transpile(circ, backend, optimization_level=0)
        counts = backend.run(circ, shots=shots).result().get_counts()
        counts_mk = backend_mk.run(circ, shots=shots).result().get_counts()
        self.assertDictAlmostEqual(counts, counts_mk, delta=0.06 * shots)
