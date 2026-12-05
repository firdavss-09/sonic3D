# sonic3d_bridge.py — Blender add-on: 3D Telemetry Bridge (Step 2)
#
# Reads the scene's object motion, collision / velocity keyframes,
# object materials (metal / wood / stone / glass) and 3D coordinates
# relative to the camera, exports them to `scene_events.json`, and
# places any ready `.wav` Foley audio into the Video Sequencer (VSE)
# at the matching frame.
#
# Install: Blender → Edit → Preferences → Add-ons → Install… → pick
# this file → enable "Sonic3D Telemetry Bridge". Panel: 3D Viewport →
# Sidebar (N) → Sonic3D.
#
# The pure functions (classify_material, compute_velocity,
# detect_events) do not need Blender and are unit-tested by
# sonic3d's smoke test with a stubbed `bpy` module.

bl_info = {
    "name": "Sonic3D Telemetry Bridge",
    "author": "sonic3d",
    "version": (0, 1, 0),
    "blender": (3, 0, 0),
    "location": "View3D > Sidebar > Sonic3D",
    "description": "Export object motion / collisions / materials as scene_events.json for the sonic3d spatial-audio mixer, and place generated Foley in the VSE.",
    "category": "Import-Export",
}

import json
import math
import os

try:
    import bpy
except ImportError:  # plain-Python test runs (smoke test) have no bpy
    bpy = None

MATERIAL_KEYWORDS = {
    "metal": ("metal", "steel", "iron", "aluminium", "aluminum", "copper", "brass"),
    "wood": ("wood", "timber", "oak", "pine", "plank"),
    "stone": ("stone", "rock", "concrete", "marble", "granite", "brick"),
    "glass": ("glass", "crystal", "mirror"),
}


def classify_material(material_name):
    """Map a Blender material name to a sonic3d material class."""
    name = (material_name or "").lower()
    for material, keywords in MATERIAL_KEYWORDS.items():
        if any(k in name for k in keywords):
            return material
    return "unknown"


def compute_velocity(prev_pos, pos, dt_seconds):
    """Velocity vector (m/s) between two sampled positions."""
    if dt_seconds <= 0:
        return (0.0, 0.0, 0.0)
    return tuple((p - q) / dt_seconds for p, q in zip(pos, prev_pos))


def vec_sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def vec_len(v):
    return math.sqrt(sum(x * x for x in v))


def detect_events(samples, fps, collision_distance=0.6, speed_threshold=0.5):
    """Pure event detector over sampled object tracks.

    `samples`: list of dicts {frame, objects: {name: {position, material}}}.
    Returns a list of event dicts (collision / movement), one per
    detected onset. A collision fires when two objects come within
    `collision_distance` while approaching; a movement event fires when
    an object's speed crosses `speed_threshold` from below.
    """
    events = []
    prev_speed = {}
    prev_dist = {}
    reported_pairs = set()
    # Seed pairwise distances from the first sample, so a collision on
    # the very next frame is detected (prev distance must be known).
    if samples:
        first_names = sorted(samples[0]["objects"])
        for a_i in range(len(first_names)):
            for b_i in range(a_i + 1, len(first_names)):
                a, b = first_names[a_i], first_names[b_i]
                prev_dist[(a, b)] = vec_len(vec_sub(
                    samples[0]["objects"][a]["position"],
                    samples[0]["objects"][b]["position"],
                ))
    for i, sample in enumerate(samples):
        if i == 0:
            continue
        prev = samples[i - 1]
        dt = (sample["frame"] - prev["frame"]) / fps
        if dt <= 0:
            continue
        for name, obj in sample["objects"].items():
            if name not in prev["objects"]:
                continue
            vel = compute_velocity(prev["objects"][name]["position"], obj["position"], dt)
            speed = vec_len(vel)
            was = prev_speed.get(name, 0.0)
            if was < speed_threshold <= speed:
                events.append({
                    "object": name,
                    "event_type": "movement",
                    "frame": sample["frame"],
                    "time_seconds": round(sample["frame"] / fps, 3),
                    "position": list(obj["position"]),
                    "velocity": list(vel),
                    "material": obj.get("material", "unknown"),
                })
            prev_speed[name] = speed
        names = sorted(sample["objects"])
        for a_i in range(len(names)):
            for b_i in range(a_i + 1, len(names)):
                a, b = names[a_i], names[b_i]
                pa = sample["objects"][a]["position"]
                pb = sample["objects"][b]["position"]
                dist = vec_len(vec_sub(pa, pb))
                key = (a, b)
                prev_d = prev_dist.get(key)
                if prev_d is not None and prev_d > collision_distance >= dist:
                    if key not in reported_pairs:
                        va = compute_velocity(prev["objects"][a]["position"], pa, dt)
                        vb = compute_velocity(prev["objects"][b]["position"], pb, dt)
                        rel = vec_sub(va, vb)
                        events.append({
                            "object": a,
                            "event_type": "collision",
                            "frame": sample["frame"],
                            "time_seconds": round(sample["frame"] / fps, 3),
                            "position": list(pa),
                            "velocity": list(rel),
                            "material": sample["objects"][a].get("material", "unknown"),
                            "other_object": b,
                        })
                        reported_pairs.add(key)
                elif dist > collision_distance * 2:
                    reported_pairs.discard(key)
                prev_dist[key] = dist
    events.sort(key=lambda e: (e["frame"], e["object"]))
    return events


# ---------------------------------------------------------------------------
# Blender-side sampling (needs bpy)
# ---------------------------------------------------------------------------

def _object_material(obj):
    if not obj.data or not hasattr(obj.data, "materials"):
        return "unknown"
    for slot in obj.data.materials:
        if slot is not None:
            return classify_material(slot.name)
    return "unknown"


def sample_scene(scene, frame_start, frame_end, step=1):
    """Sample every mesh object's position/material per frame."""
    samples = []
    objects = [o for o in scene.objects if o.type == "MESH"]
    for frame in range(frame_start, frame_end + 1, step):
        scene.frame_set(frame)
        entry = {"frame": frame, "objects": {}}
        for obj in objects:
            entry["objects"][obj.name] = {
                "position": tuple(round(v, 4) for v in obj.matrix_world.translation),
                "material": _object_material(obj),
            }
        samples.append(entry)
    return samples


def build_scene_events(scene, samples, events, audio_dir):
    """Attach camera distance + audio prompts/files to raw events."""
    fps = scene.render.fps / scene.render.fps_base
    cam = scene.camera
    cam_pos = tuple(cam.matrix_world.translation) if cam else (0.0, 0.0, 0.0)
    cam_fwd = (0.0, -1.0, 0.0)
    if cam is not None:
        # Camera looks down its local -Z axis.
        fwd = cam.matrix_world.to_quaternion() @ __import__("mathutils").Vector((0.0, 0.0, -1.0))
        cam_fwd = tuple(round(v, 4) for v in fwd)
    out_events = []
    for ev in events:
        pos = tuple(ev["position"])
        dist = round(vec_len(vec_sub(pos, cam_pos)), 3)
        audio_file = None
        if audio_dir:
            candidate = os.path.join(audio_dir, "%s_%d.wav" % (ev["object"], ev["frame"]))
            if os.path.exists(candidate):
                audio_file = os.path.basename(candidate)
        out_events.append({
            "object": ev["object"],
            "event_type": ev["event_type"],
            "frame": ev["frame"],
            "time_seconds": ev["time_seconds"],
            "position": list(pos),
            "velocity": list(ev["velocity"]),
            "material": ev["material"],
            "distance_to_camera": dist,
            "audio_prompt": "",
            "audio_file": audio_file,
            "duration_seconds": 1.0,
        })
    return {
        "scene": scene.name,
        "fps": fps,
        "camera_position": list(cam_pos),
        "camera_forward": list(cam_fwd),
        "events": out_events,
    }


def place_audio_in_sequencer(scene, events_data, audio_dir):
    """Place every event's ready .wav into the Video Sequencer (VSE)."""
    if not audio_dir:
        return 0
    if not scene.sequence_editor:
        scene.sequence_editor_create()
    seq = scene.sequence_editor
    placed = 0
    for ev in events_data["events"]:
        if not ev.get("audio_file"):
            continue
        path = os.path.join(audio_dir, ev["audio_file"])
        if not os.path.exists(path):
            continue
        channel = 2 + (placed % 6)  # audio channels 2..7, avoid video ch 1
        strip = seq.strips.new_sound(
            name="%s_%d" % (ev["object"], ev["frame"]),
            filepath=path,
            channel=channel,
            frame_start=int(ev["frame"]),
        )
        strip.volume = 1.0
        placed += 1
    return placed


def export_scene_events(context, output_path, audio_dir, frame_start, frame_end, step):
    scene = context.scene
    fps = scene.render.fps / scene.render.fps_base
    samples = sample_scene(scene, frame_start, frame_end, step)
    raw = detect_events(samples, fps)
    data = build_scene_events(scene, samples, raw, audio_dir)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    placed = place_audio_in_sequencer(scene, data, audio_dir)
    return len(data["events"]), placed


# ---------------------------------------------------------------------------
# Blender UI (only registered when bpy exists)
# ---------------------------------------------------------------------------

if bpy is not None:

    class Sonic3DProperties(bpy.types.PropertyGroup):
        audio_dir: bpy.props.StringProperty(
            name="Audio folder",
            description="Folder with generated .wav Foley files (named <Object>_<frame>.wav)",
            default="//sonic3d_audio/",
            subtype="DIR_PATH",
        )
        frame_step: bpy.props.IntProperty(
            name="Sample every N frames", default=1, min=1, max=24
        )
        collision_distance: bpy.props.FloatProperty(
            name="Collision distance (m)", default=0.6, min=0.05, max=5.0
        )

    class SONIC3D_OT_export(bpy.types.Operator):
        bl_idname = "sonic3d.export_events"
        bl_label = "Export scene_events.json"
        bl_description = "Export motion/collision/material telemetry and place ready Foley in the VSE"

        def execute(self, context):
            props = context.scene.sonic3d_props
            audio_dir = bpy.path.abspath(props.audio_dir)
            out_dir = bpy.path.abspath("//sonic3d/")
            os.makedirs(out_dir, exist_ok=True)
            output_path = os.path.join(out_dir, "scene_events.json")
            scene = context.scene
            count, placed = export_scene_events(
                context, output_path, audio_dir,
                scene.frame_start, scene.frame_end, props.frame_step,
            )
            self.report(
                {"INFO"},
                "sonic3d: %d events -> %s, %d audio strips placed in VSE"
                % (count, output_path, placed),
            )
            return {"FINISHED"}

    class SONIC3D_PT_panel(bpy.types.Panel):
        bl_label = "Sonic3D Telemetry"
        bl_idname = "SONIC3D_PT_panel"
        bl_space_type = "VIEW_3D"
        bl_region_type = "UI"
        bl_category = "Sonic3D"

        def draw(self, context):
            layout = self.layout
            props = context.scene.sonic3d_props
            layout.prop(props, "audio_dir")
            layout.prop(props, "frame_step")
            layout.prop(props, "collision_distance")
            layout.operator("sonic3d.export_events")

    _CLASSES = (Sonic3DProperties, SONIC3D_OT_export, SONIC3D_PT_panel)

    def register():
        for cls in _CLASSES:
            bpy.utils.register_class(cls)
        bpy.types.Scene.sonic3d_props = bpy.props.PointerProperty(type=Sonic3DProperties)

    def unregister():
        for cls in reversed(_CLASSES):
            bpy.utils.unregister_class(cls)
        del bpy.types.Scene.sonic3d_props

else:

    def register():
        raise RuntimeError("bpy is not available — this file must run inside Blender")

    def unregister():
        pass
