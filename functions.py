import numpy as np
from scipy.ndimage import gaussian_filter1d, center_of_mass
import pyclesperanto_prototype as cle
import matplotlib.pyplot as plt


def show(image_to_show, labels=False):
    """Max-intensity projections along x, y, z side by side."""
    projection_x = cle.maximum_x_projection(image_to_show)
    projection_y = cle.maximum_y_projection(image_to_show)
    projection_z = cle.maximum_z_projection(image_to_show)

    fig, axs = plt.subplots(1, 3, figsize=(15, 15))
    cle.imshow(projection_x, plot=axs[0], labels=labels)
    cle.imshow(projection_y, plot=axs[1], labels=labels)
    cle.imshow(projection_z, plot=axs[2], labels=labels)
    plt.show()


def signal_aware_z_normalization(resampled_img, sigma=2):
    """Correct z-dependent intensity attenuation using a foreground-aware per-slice mean.

    Foreground is estimated as everything above the 10th-percentile background; the
    per-slice foreground mean is smoothed along z and each slice is rescaled to the
    global mean.
    """
    # create output image
    equalized_stack = cle.create_like(resampled_img)

    # allocate 2D helper images
    a_slice = cle.create([resampled_img.shape[2], resampled_img.shape[1]])
    foreground = cle.create_like(a_slice)
    corrected_slice = cle.create_like(a_slice)

    num_slices = resampled_img.shape[0]
    slice_means = []

    # --- Step 1: foreground-aware mean per slice ---
    for z in range(num_slices):
        cle.copy_slice(resampled_img, a_slice, z)

        # estimate background (10th percentile)
        background = np.percentile(cle.pull(a_slice), 10)

        # subtract background
        cle.add_image_and_scalar(a_slice, foreground, -background)

        # clip to zero
        cle.maximum_image_and_scalar(foreground, foreground, 0)

        # mean of foreground only
        data = cle.pull(foreground)
        mask = data > 0
        slice_means.append(np.mean(data[mask]) if np.any(mask) else np.nan)

    slice_means = np.array(slice_means)

    # --- Step 2: smooth Z-profile ---
    valid = ~np.isnan(slice_means)
    smoothed_means = np.interp(
        np.arange(num_slices),
        np.arange(num_slices)[valid],
        gaussian_filter1d(slice_means[valid], sigma=sigma),
    )

    # --- Step 3: global reference ---
    global_mean = np.nanmean(smoothed_means)

    # --- Step 4: apply normalization ---
    for z in range(num_slices):
        cle.copy_slice(resampled_img, a_slice, z)
        correction_factor = global_mean / smoothed_means[z]
        cle.multiply_image_and_scalar(a_slice, corrected_slice, correction_factor)
        cle.copy_slice(corrected_slice, equalized_stack, z)

    return equalized_stack


def segment_nuclei(nuclei_norm, spot_sigma=3, outline_sigma=1,
                   tophat_radius=(10, 10, 5), min_size=100, return_intermediates=False):
    """Background-subtract, Voronoi-Otsu label, and size-filter the nuclei channel.

    Returns the filtered label image (a pyclesperanto image). ``spot_sigma`` is the
    dominant knob: lower splits nuclei (over-segmentation), higher merges them.
    """
    background_subtracted = cle.top_hat_box(nuclei_norm, radius_x=tophat_radius[0], radius_y=tophat_radius[1],radius_z=tophat_radius[2])
    segmented = cle.voronoi_otsu_labeling(background_subtracted, spot_sigma=spot_sigma, outline_sigma=outline_sigma)
    destination = cle.create_like(segmented)
    filtered = cle.exclude_small_labels(segmented, destination, min_size)
    #Turn on bz setting to True to visualize filtered, segmented and background_subtracted
    if return_intermediates:
        return filtered, segmented, background_subtracted
    return filtered

def label_celltypes(filtered, cancer_norm, macro_norm, percentile=5):
    """Assign each nucleus to cancer or macrophage.

    Per-label mean intensity in the cancer and macro channels; a per-channel
    ``percentile`` floor drops dim nuclei; ``ratio = cancer / macro`` decides the
    type (cancer if ratio > 1, macro if ratio < 1).

    Returns ``(labels_cancer, labels_macro, cancer_values, macro_values)`` where
    the boolean arrays are indexed by label id (index 0 = background) and the
    value arrays exclude background.
    """
    labels_np = cle.pull(filtered).astype(np.int32)
    cancer_np = cle.pull(cancer_norm)
    macro_np = cle.pull(macro_norm)

    n_labels = int(labels_np.max() + 1)  # include label 0

    # Compute mean intensity per label
    mean_intensity_cancer = np.zeros(n_labels)
    mean_intensity_macro = np.zeros(n_labels)

    for label_id in range(1, n_labels):
        mask = labels_np == label_id
        if np.any(mask):
            mean_intensity_cancer[label_id] = cancer_np[mask].mean()
            mean_intensity_macro[label_id] = macro_np[mask].mean()

    # Assign nuclei based on intensity
    cancer_values = mean_intensity_cancer[1:]  # exclude background
    macro_values = mean_intensity_macro[1:]

    cancer_thresh = np.percentile(cancer_values, percentile)
    macro_thresh = np.percentile(macro_values, percentile)

    eps = 1e-6
    ratio = cancer_values / (macro_values + eps)

    labels_cancer = np.zeros(n_labels, dtype=bool)
    labels_macro = np.zeros(n_labels, dtype=bool)
    labels_cancer[1:] = (ratio > 1) & (cancer_values > cancer_thresh)
    labels_macro[1:] = (1 > ratio) & (macro_values > macro_thresh)

    labels_unassigned = np.zeros(n_labels, dtype=bool)
    labels_unassigned[1:] = ~labels_cancer[1:] & ~labels_macro[1:]

    return labels_cancer, labels_macro, cancer_values, macro_values, labels_unassigned  


def build_celltype_masks(labels_np, labels_cancer, labels_macro):
    """Paint cancer/macrophage nuclei into separate uint8 label volumes (for napari)."""
    cancer_nuclei = np.zeros_like(labels_np, dtype=np.uint8)
    macro_nuclei = np.zeros_like(labels_np, dtype=np.uint8)
    for label_id in range(1, labels_np.max() + 1):
        mask = labels_np == label_id
        if labels_cancer[label_id]:
            cancer_nuclei[mask] = 1
        elif labels_macro[label_id]:
            macro_nuclei[mask] = 1
    return cancer_nuclei, macro_nuclei


def compute_centroids(labels_np):
    """Center of mass for each label (index 0 = background, left at origin)."""
    n_labels = labels_np.max() + 1

    centroids = np.zeros((n_labels, 3), dtype=float)
    for label_id in range(1, n_labels):
        mask = labels_np == label_id
        if np.any(mask):
            centroids[label_id] = center_of_mass(mask)

    return centroids

def segment_spheroid(equalized_nuclei):
    """Build the spheroid mask from the normalized nuclei stack.

    Blur -> Otsu -> opening -> connected components -> closing -> edge. Returns
    ``(sealed, spheroid_surface)`` as cle images: the filled spheroid mask and
    its one-voxel boundary.
    """
    nuclei_gpu = cle.push(equalized_nuclei)
    blurred = cle.gaussian_blur(nuclei_gpu, sigma_x=10, sigma_y=10, sigma_z=10)
    spheroid_mask = cle.threshold_otsu(blurred)
    spheroid_mask = cle.opening_sphere(spheroid_mask, radius_x=10, radius_y=10, radius_z=10)
    labels_obj = cle.connected_components_labeling_box(spheroid_mask)
    sealed = cle.closing_sphere(labels_obj, radius_x=8, radius_y=8, radius_z=4)  # smaller in Z because of anisotropy
    spheroid_surface = cle.binary_edge_detection(sealed)
    return sealed, spheroid_surface


def spheroid_metrics(sealed, valid_centroids,
                     is_cancer, is_macro, voxel_volume=1.0):
    """Spheroid volume (from the FILLED mask) plus inside-cell counts.

    ``voxel_volume`` defaults to 1.0 µm³ (the resampled 1 µm isotropic grid).
    Returns a dict with ``spheroid_volume``, ``n_cells_inside``,
    ``n_cancer_inside``, ``n_macro_inside``, ``cell_density`` and the
    ``inside_spheroid`` boolean array aligned with ``valid_centroids``.

    """

    spheroid_mask_np = cle.pull(sealed).astype(bool)

    n_voxels = np.sum(spheroid_mask_np)
    spheroid_volume = n_voxels * voxel_volume

    inside_spheroid = np.array([
        spheroid_mask_np[int(round(z)), int(round(y)), int(round(x))]
        for z, y, x in valid_centroids
    ])

    n_cells_inside = int(np.sum(inside_spheroid))
    n_cancer_inside = np.sum(is_cancer & inside_spheroid)
    n_macro_inside = np.sum(is_macro & inside_spheroid)
    n_unassigned_inside = n_cells_inside - n_cancer_inside - n_macro_inside
    cell_density = n_cells_inside / spheroid_volume

    return {
        "spheroid_volume": spheroid_volume,
        "n_cells_inside": n_cells_inside,
        "n_cancer_inside": n_cancer_inside,
        "n_macro_inside": n_macro_inside,
        "n_unassigned_inside": n_unassigned_inside,
        "cell_density": cell_density,
        "inside_spheroid": inside_spheroid,
    }

def label_volumes(labels_np):
    """Voxel count (== um^3 at 1 um isotropic) of each non-background label."""
    counts = np.bincount(labels_np.ravel())
    return counts[1:]  # drop background
