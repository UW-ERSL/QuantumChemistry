from pyencode import encode, WALSH, STEP, SPARSE, GEOMETRIC
# Quick test: Fermi-Hubbard PREP (from your paper Fig 11)
circuit, info = encode(WALSH(k=1, c_pos=1.0, c_neg=4.0), N=16)
print(f'WALSH: {info.gate_count} gates, complexity={info.complexity}')