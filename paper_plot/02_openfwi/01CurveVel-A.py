from generalization_common import ROOT, generate


generate(
    data_path=ROOT / "dataset/test/CurveVel-A.npy",
    sample_index=493,
    source_x=21,
    source_z=2,
    frame_index=25,
    velocity_title="CurveVel-A Velocity Model",
    output_name="01CurveVel-A",
)
