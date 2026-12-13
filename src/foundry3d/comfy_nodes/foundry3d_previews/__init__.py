import json
import os

import folder_paths


class Foundry3DSaveVoxels:
    RETURN_TYPES = ()
    OUTPUT_NODE = True
    FUNCTION = 'save'
    CATEGORY = '3d'
    DESCRIPTION = 'Saves the occupied cells of a voxel grid as a small JSON file.'

    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'voxel': ('VOXEL',), 'filename_prefix': ('STRING', {'default': 'foundry3d/voxels'})}}

    def save(self, voxel, filename_prefix):
        folder, name, counter, subfolder, _ = folder_paths.get_save_image_path(filename_prefix, folder_paths.get_output_directory())
        grid = voxel.data[0] > 0.5
        saved = f'{name}_{counter:05}_.json'
        with open(os.path.join(folder, saved), 'w') as handle:
            json.dump({'resolution': list(grid.shape), 'cells': grid.nonzero().int().cpu().tolist()}, handle, separators=(',', ':'))
        return {'ui': {'voxels': [{'filename': saved, 'subfolder': subfolder, 'type': 'output'}]}}


NODE_CLASS_MAPPINGS = {'Foundry3DSaveVoxels': Foundry3DSaveVoxels}
NODE_DISPLAY_NAME_MAPPINGS = {'Foundry3DSaveVoxels': 'Save Voxel Cells (foundry3d)'}
