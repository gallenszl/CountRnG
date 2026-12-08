import json
import random

import torch

from data.dataset_objaverse import ObjaverseDataset


class GSODataset_ours(ObjaverseDataset):
    """GSO evaluation set: 25 rendered views per object, read from loose files.

    Which views of an object are used:
      * with ``inference.view_idx_file_path``: a JSON ``{object: {"context": [...], "target": [...]}}``. Objects are
        looked up by name and only the objects listed there are evaluated. The numbers of input and target views
        must agree with ``training.val_dataset_cfgs.training.num_input_views`` / ``num_target_views``
        (``check_view_counts=False`` skips this check, for tools that query the views one by one).
      * without it: 14 views per object are drawn with ``random.seed(0)`` in the order of the split file; the first
        4 are the inputs and the last 10 the targets. This is the protocol of RnG. For the full split
        ``data/gso.txt`` it gives exactly the table stored in ``gso_pairs.txt``; for any other split file the
        views of an object depend on its position in the file.
    """

    NUM_FRAMES = 25      # rendered views per GSO object
    NUM_DRAWN = 14       # views drawn per object when no view table is given

    def __init__(self, config, check_view_counts=True):
        # ObjaverseDataset.__init__ is deliberately not called: it reads the list and the roots of the training
        # set, which evaluation does not need. Everything preprocess_frames() uses is set here.
        self.config = config
        val_cfg = config.training.val_dataset_cfgs
        self.root_path = val_cfg.root_dir
        self.use_tar = False
        self.tar_root_path = None
        self.fov = 0.6981317007977318
        self.roll_augment_max_deg = 0.0      # evaluation never rolls the cameras
        # Low-resolution protocol: the inputs are degraded exactly as in training (lowres_px), and the loader also
        # returns clean references at the evaluation resolution (image_eval / depth_eval / alpha_eval).
        self.lowres_px = int(config.training.get("lowres_px", 0))
        self.eval_px = int(config.inference.get("eval_resolution", 0)) if hasattr(config, "inference") else 0
        self.emit_eval = self.eval_px > 0

        with open(val_cfg.split_file, 'r') as f:
            self.all_object_list = f.readlines()
        self.all_object_list = [i.strip() for i in self.all_object_list]

        n_in, n_tgt = int(val_cfg.training.num_input_views), int(val_cfg.training.num_target_views)

        random.seed(0)
        self.rand_idx = [random.sample(range(0, self.NUM_FRAMES), self.NUM_DRAWN) for _ in range(len(self.all_object_list))]
        self.view_idx_list = None
        view_idx_file_path = self.config.inference.get("view_idx_file_path", None)
        if view_idx_file_path is not None:
            with open(view_idx_file_path, 'r') as f:
                view_idx_list = json.load(f)
            view_idx_list = {k: v for k, v in view_idx_list.items() if v is not None}
            listed = [object_name for object_name in self.all_object_list if object_name in view_idx_list]
            if not listed:
                raise ValueError(f"none of the objects of {val_cfg.split_file} is in the view table {view_idx_file_path}")
            for object_name in listed:
                context, target = view_idx_list[object_name]["context"], view_idx_list[object_name]["target"]
                if check_view_counts and (len(context) != n_in or len(target) != n_tgt):
                    raise ValueError(
                        f"view table entry '{object_name}' has {len(context)} input and {len(target)} target views, but the "
                        f"config asks for {n_in} and {n_tgt} (training.val_dataset_cfgs.training.num_input_views / "
                        f"num_target_views): {view_idx_file_path}")
                if any(not (0 <= int(i) < self.NUM_FRAMES) for i in list(context) + list(target)):
                    raise ValueError(f"view table entry '{object_name}' has a view index outside 0..{self.NUM_FRAMES - 1}")
            if len(listed) < len(self.all_object_list):
                print(f"[{type(self).__name__}] the view table lists {len(listed)} of the {len(self.all_object_list)} objects "
                      f"of {val_cfg.split_file}: only these are evaluated", flush=True)
            self.all_object_list = listed
            self.view_idx_list = view_idx_list
        elif check_view_counts and n_in + n_tgt != self.NUM_DRAWN:
            raise ValueError(
                f"without a view table the loader draws {self.NUM_DRAWN} views per object (4 inputs + 10 targets), but the "
                f"config asks for {n_in} inputs + {n_tgt} targets; give inference.view_idx_file_path for other settings")

    def view_selector(self, idx):
        if self.view_idx_list is not None:
            object_name = self.all_object_list[idx]
            current_view_idx = self.view_idx_list[object_name]
            return current_view_idx["context"] + current_view_idx["target"]
        return self.rand_idx[idx]

    def __getitem__(self, idx):
        object_name = self.all_object_list[idx]
        image_indices = self.view_selector(idx)

        # preprocess_frames also returns the alpha masks (7th item) and, when emit_eval is on, the clean
        # references at the evaluation resolution.
        pf = self.preprocess_frames(object_name, image_indices, return_extras=self.emit_eval)
        input_images, input_fxfycxcy, input_intrinsics, input_c2ws, point_maps, depth_maps, alpha_masks = pf[:7]
        extras = pf[7] if self.emit_eval else {}   # image_eval / depth_eval / alpha_eval
        extrinsic = torch.inverse(input_c2ws)

        image_indices = torch.tensor(image_indices).long().unsqueeze(-1)  # [v, 1]
        scene_indices = torch.full_like(image_indices, idx)  # [v, 1]
        indices = torch.cat([image_indices, scene_indices], dim=-1)  # [v, 2]

        return {
            "image": input_images,
            "c2w": input_c2ws,
            "extrinsic": extrinsic,
            "fxfycxcy": input_fxfycxcy,
            "intrinsic": input_intrinsics,
            "index": indices,
            "scene_name": object_name,
            "depth_map": depth_maps,
            "point_map": point_maps,
            "alpha_mask": alpha_masks,
            **extras,
        }
