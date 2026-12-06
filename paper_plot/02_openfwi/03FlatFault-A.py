from generalization_common import ROOT, generate


generate(
    data_path=ROOT / "dataset/test/FlatFault-A.npy",
    sample_index=292,
    source_x=41,
    source_z=2,
    frame_index=25,
    velocity_title="FlatFault-A Velocity Model",
    output_name="03FlatFault-A",
)
