from generalization_common import ROOT, generate


generate(
    data_path=ROOT / "dataset/test/FlatFault-B.npy",
    sample_index=399,
    source_x=31,
    source_z=2,
    frame_index=25,
    velocity_title="FlatFault-B Velocity Model",
    output_name="02FlatFault-B",
)
