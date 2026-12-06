from generalization_common import ROOT, generate


generate(
    data_path=ROOT / "dataset/test/CurveVel-B.npy",
    sample_index=486,
    source_x=51,
    source_z=2,
    frame_index=25,
    velocity_title="CurveVel-B Velocity Model",
    output_name="04CurveVel-B",
)
