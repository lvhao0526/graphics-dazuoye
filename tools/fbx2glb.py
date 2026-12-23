import bpy, sys
a = sys.argv[sys.argv.index("--")+1:]
src, dst = a[0], a[1]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=src)
arm = [o for o in bpy.context.scene.objects if o.type == 'ARMATURE']
me  = [o for o in bpy.context.scene.objects if o.type == 'MESH']
print("armature", len(arm), "mesh", len(me))
bpy.ops.export_scene.gltf(filepath=dst, export_format='GLB',
                          export_animations=True, export_skins=True,
                          export_apply=True)
