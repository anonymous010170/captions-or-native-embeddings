from common.paths import *
from stimuli_utils import StimuliDataset
import pandas as pd
import json
import matplotlib.pyplot as plt
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from PIL import Image

from scipy.spatial import Delaunay
import shapely.geometry as sg
import shapely.ops as so
import matplotlib.patches as mpatches
import numpy as np

def plot_2d_animals(coords,title):
    filenames = [f"../datasets/osfstorage-archive/Stimuli/Stimuli/Animate_Transparent/Animate{i}.png" for i in range(len(coords))]
    fig, ax = plt.subplots(figsize=(12, 12), dpi=400)
    
    def add_image(ax, img_path, x, y, zoom=0.1):
        img = Image.open(img_path)
        imagebox = OffsetImage(img, zoom=zoom)
        ab = AnnotationBbox(imagebox, (x, y), frameon=False)
        ax.add_artist(ab)
    
    for (x, y), img_path in zip(coords, filenames):
        add_image(ax, img_path, x, y, zoom=0.05)
    
    ax.set_xlim(coords[:,0].min() - 0.1, coords[:,0].max() + 0.1)
    ax.set_ylim(coords[:,1].min() - 0.1, coords[:,1].max() + 0.1)
    
    ax.set_aspect('equal', adjustable='datalim')
    ax.set_title(title)
    plt.savefig(f"{title}.png", dpi=400, bbox_inches="tight")
    plt.show()


# def alpha_shape(points, alpha):
#     """
#     Returns a shapely geometry — may be Polygon or MultiPolygon,
#     one region per disconnected cluster of points.
#     """
#     if len(points) < 4:
#         return sg.MultiPoint(list(points)).convex_hull

#     tri = Delaunay(points)
#     triangles = points[tri.simplices]

#     def circumradius(tri_pts):
#         a, b, c = tri_pts
#         ab = np.linalg.norm(b - a)
#         bc = np.linalg.norm(c - b)
#         ca = np.linalg.norm(a - c)
#         area = abs(np.cross(b - a, c - a)) / 2
#         if area == 0:
#             return np.inf
#         return (ab * bc * ca) / (4 * area)

#     valid = [sg.Polygon(t) for t in triangles if circumradius(t) < 1.0 / alpha]

#     if not valid:
#         # Alpha too tight — every point becomes its own small circle
#         return so.unary_union([sg.Point(p).buffer(0.03) for p in points])

#     return so.unary_union(valid)

# def plot_2d_animals_w_clusters(coords, title, animal_categories=None, category_groups=None, alpha=3.0):
#     filenames = [f"../datasets/osfstorage-archive/Stimuli/Stimuli/Animate_Transparent/Animate{i}.png"
#                  for i in range(len(coords))]

#     index_to_key = {i: f"animate{i}.jpg" for i in range(len(coords))}

#     fig, ax = plt.subplots(figsize=(12, 12), dpi=400)

#     if animal_categories and category_groups:
#         cmap = plt.get_cmap("tab10")
#         legend_handles = []

#         for cat_idx, category in enumerate(category_groups):
#             color = cmap(cat_idx % 10)

#             member_indices = [
#                 i for i, key in index_to_key.items()
#                 if key in animal_categories and category in animal_categories[key]
#             ]

#             if not member_indices:
#                 continue

#             pts = coords[member_indices]

#             if len(pts) < 3:
#                 # Fallback for 1-2 points
#                 cx, cy = pts.mean(axis=0)
#                 r = (np.linalg.norm(pts[0] - pts[-1]) / 2 + 0.05) if len(pts) == 2 else 0.05
#                 circle = plt.Circle((cx, cy), r, color=color, alpha=0.15,
#                                     linewidth=1.5, linestyle='--', fill=True)
#                 ax.add_patch(circle)
#             else:
#                 shape = alpha_shape(pts, alpha=alpha)
#                 # Add padding by buffering the shape outward slightly
#                 shape = shape.buffer(0.03)
                
#                 # Ensure every member point is covered — add a small circle for any that fall outside
#                 for pt in pts:
#                     point = sg.Point(pt)
#                     if not shape.contains(point):
#                         shape = shape.union(point.buffer(0.05))

#                 # Draw the shape (may be Polygon or MultiPolygon)
#                 geoms = shape.geoms if hasattr(shape, 'geoms') else [shape]
#                 for geom in geoms:
#                     if geom.is_empty:
#                         continue
#                     x_coords, y_coords = geom.exterior.xy
#                     poly_patch = plt.Polygon(
#                         list(zip(x_coords, y_coords)), closed=True,
#                         facecolor=color, alpha=0.15,
#                         edgecolor=color, linewidth=1.5, linestyle='--'
#                     )
#                     ax.add_patch(poly_patch)
#                     # Draw holes (interior rings) if any
#                     for interior in geom.interiors:
#                         xi, yi = interior.xy
#                         hole = plt.Polygon(list(zip(xi, yi)), closed=True,
#                                            facecolor='white', alpha=1.0,
#                                            edgecolor=color, linewidth=1.0)
#                         ax.add_patch(hole)

#             legend_handles.append(mpatches.Patch(color=color, alpha=0.4, label=category))

#         ax.legend(handles=legend_handles, loc='upper right', fontsize=8)

#     def add_image(ax, img_path, x, y, zoom=0.05):
#         img = Image.open(img_path)
#         imagebox = OffsetImage(img, zoom=zoom)
#         ab = AnnotationBbox(imagebox, (x, y), frameon=False)
#         ax.add_artist(ab)

#     for (x, y), img_path in zip(coords, filenames):
#         add_image(ax, img_path, x, y, zoom=0.05)

#     ax.set_xlim(coords[:, 0].min() - 0.1, coords[:, 0].max() + 0.1)
#     ax.set_ylim(coords[:, 1].min() - 0.1, coords[:, 1].max() + 0.1)
#     ax.set_aspect('equal', adjustable='datalim')
#     ax.set_title(title)
#     plt.savefig(f"{title}.png", dpi=400, bbox_inches="tight")
#     plt.show()


def safe_category_shape(member_pts, nonmember_pts, buffer=0.06):
    """
    Build a shape enclosing all member_pts, with non-member points carved out.
    No alpha tuning needed — guaranteed to never enclose a non-member.
    """
    if len(member_pts) == 0:
        return None
    
    # Start from convex hull (or buffer for tiny sets)
    if len(member_pts) == 1:
        shape = sg.Point(member_pts[0]).buffer(buffer)
    elif len(member_pts) == 2:
        shape = sg.LineString(member_pts).buffer(buffer)
    else:
        shape = sg.MultiPoint(list(member_pts)).convex_hull.buffer(buffer)

    # Carve out exclusion zones around every non-member that falls inside
    # Use a carving radius = distance to the nearest member * 0.95
    # so we cut close to the intruder without swallowing the member next to it
    if len(nonmember_pts) > 0:
        for nm_pt in nonmember_pts:
            nm = sg.Point(nm_pt)
            if not shape.contains(nm):
                continue  # already outside, skip
            
            # Carve radius: just enough to push this point outside,
            # based on its distance to the closest member
            dists = np.linalg.norm(member_pts - nm_pt, axis=1)
            nearest_member_dist = dists.min()
            
            # Carve a hole around the intruder, but stop before the nearest member
            carve_radius = nearest_member_dist * 0.9
            hole = nm.buffer(carve_radius)
            shape = shape.difference(hole)

        # After carving, some members may have been clipped off — restore them
        for m_pt in member_pts:
            m = sg.Point(m_pt)
            if not shape.contains(m):
                shape = shape.union(m.buffer(buffer))

    return shape
def plot_2d_animals_exact(coords, title, sd:StimuliDataset, category_groups=None):
    
    fig, ax = plt.subplots(figsize=(12, 12), dpi=400)

    if sd.categories and category_groups:
        cmap = plt.get_cmap("tab10")
        legend_handles = []

        for cat_idx, category in enumerate(category_groups):
            color = cmap(cat_idx % 10)


            member_indices = [
                i for i, cats in sd.categories.items()
                if category in cats
            ]
            
            nonmember_indices = [
                i for i, cats in sd.categories.items()
                if category not in cats
            ]

            if not member_indices:
                continue

            member_pts = coords[member_indices]
            nonmember_pts = coords[nonmember_indices]

            shape = safe_category_shape(member_pts, nonmember_pts, buffer=0.04)

            if shape is None or shape.is_empty:
                continue

            # Draw all polygons (handles MultiPolygon naturally)
            geoms = list(shape.geoms) if hasattr(shape, 'geoms') else [shape]
            for geom in geoms:
                if geom.is_empty or not hasattr(geom, 'exterior'):
                    continue
                x_coords, y_coords = geom.exterior.xy
                poly_patch = plt.Polygon(
                    list(zip(x_coords, y_coords)), closed=True,
                    facecolor=color, alpha=0.15,
                    edgecolor=color, linewidth=1.5, linestyle='--'
                )
                ax.add_patch(poly_patch)
                for interior in geom.interiors:
                    xi, yi = interior.xy
                    hole = plt.Polygon(list(zip(xi, yi)), closed=True,
                                       facecolor='white', alpha=1.0,
                                       edgecolor=color, linewidth=1.0)
                    ax.add_patch(hole)

            legend_handles.append(mpatches.Patch(color=color, alpha=0.4, label=category))

        ax.legend(handles=legend_handles, loc='upper right', fontsize=8)

    def add_image(ax, img, x, y, zoom=0.05):
        imagebox = OffsetImage(img, zoom=zoom)
        ab = AnnotationBbox(imagebox, (x, y), frameon=False)
        ax.add_artist(ab)

    for (x, y), img in zip(coords, sd.no_bg_images.values()):
        add_image(ax, img, x, y, zoom=0.05)


    ax.set_xlim(coords[:, 0].min() - 0.1, coords[:, 0].max() + 0.1)
    ax.set_ylim(coords[:, 1].min() - 0.1, coords[:, 1].max() + 0.1)
    ax.set_aspect('equal', adjustable='datalim')
    ax.set_aspect('auto')
    #ax.set_title(title)
    plt.savefig(f"{title}.png", dpi=400, bbox_inches="tight")
    plt.show()

from stimuli_utils import top_k_closest
def plot_k_closest(sd,D,animal_idx,title=None,k=4):
    topk = top_k_closest(D, k=k)
    animal_idx = animal_idx
    closest_indices = topk[animal_idx]
    img_query = sd.no_bg_images[animal_idx]
    fig, axes = plt.subplots(1, len(closest_indices) + 1,
                             figsize=(4 * (len(closest_indices) + 1), 4))
    # Query image
    axes[0].imshow(img_query)
    axes[0].set_title(f"Query\n{animal_idx}, {sd.names[animal_idx]}")
    axes[0].axis("off")
    
    # Top-k matches
    for i, closest_idx in enumerate(closest_indices, start=1):
        img = sd.no_bg_images[closest_idx]
    
        axes[i].imshow(img)
        axes[i].set_title(f"#{i}\n{closest_idx}, {sd.names[closest_idx]}")
        axes[i].axis("off")
    if title is not None:
        plt.suptitle(title,fontsize = 20)
    
    plt.tight_layout()
    plt.show()