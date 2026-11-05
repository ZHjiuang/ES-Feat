import argparse
import os
import time

import cv2
import numpy as np

from modules.esfeat import ESFeat


DEFAULT_WEIGHTS = {
    "l": os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights", "esfeat_l.pth"),
    "m": os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights", "esfeat_m.pth"),
    "s": os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights", "esfeat_s.pth"),
}


def argparser():
    parser = argparse.ArgumentParser(description="Configuration for the ESFeat image matching demo.")
    parser.add_argument(
        "--model",
        "-m",
        type=str,
        choices=["l", "m", "s", "all"],
        default="l",
        help="Model scale to evaluate: 'l' (large), 'm' (medium), 's' (small), or 'all'.",
    )
    parser.add_argument(
        "--weights",
        "-w",
        type=str,
        default=None,
        help="Optional custom path to weight file (overrides default weight path for --model).",
    )
    parser.add_argument(
        "--max_kpts",
        type=int,
        default=10000,
        help="Maximum number of keypoints to extract.",
    )
    parser.add_argument(
        "--min_cossim",
        type=float,
        default=0.82,
        help="Minimum cosine similarity threshold for descriptor matching.",
    )
    parser.add_argument(
        "--query",
        type=str,
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "img", "1.jpg"),
        help="Path to the query image.",
    )
    parser.add_argument(
        "--gallery",
        type=str,
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "img", "1.jpg"),
        help="Path to the gallery (reference) image.",
    )
    parser.add_argument(
        "--angle",
        type=float,
        default=120.0,
        help="Rotation angle (in degrees) applied to the query image.",
    )
    parser.add_argument(
        "--no_display",
        action="store_true",
        help="Run without opening OpenCV GUI windows.",
    )
    return parser.parse_args()


def perspective_draw(img1_projected, img2):
    """Blend the warped query image onto the gallery image with increased brightness."""
    if img1_projected.ndim != 2:
        gray_projected = cv2.cvtColor(img1_projected, cv2.COLOR_BGR2GRAY)
    else:
        gray_projected = img1_projected
    _, mask_projected = cv2.threshold(gray_projected, 1, 255, cv2.THRESH_BINARY)

    brightness_increase = 20
    img1_brightened = cv2.add(img1_projected, np.ones_like(img1_projected) * brightness_increase)

    result = img2.copy()
    result = cv2.bitwise_and(result, result, mask=cv2.bitwise_not(mask_projected))
    result += cv2.bitwise_and(img1_brightened, img1_brightened, mask=mask_projected)
    return result


def rotate_image(image, angle):
    """Rotate an image without cropping and pad borders with black pixels."""
    if angle == 0:
        return image
    h, w = image.shape[:2]
    rotation_matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)

    cos = np.abs(rotation_matrix[0, 0])
    sin = np.abs(rotation_matrix[0, 1])
    new_w = int((h * sin) + (w * cos))
    new_h = int((h * cos) + (w * sin))

    rotation_matrix[0, 2] += (new_w - w) / 2
    rotation_matrix[1, 2] += (new_h - h) / 2

    return cv2.warpAffine(
        image,
        rotation_matrix,
        (new_w, new_h),
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )


class MatchingDemo:
    """Image matching and homography projection demo using ESFeat."""

    def __init__(self, args, model_size="l", weights_path=None):
        self.args = args
        self.model_size = model_size
        self.weights_path = weights_path or DEFAULT_WEIGHTS[model_size]

        self.ref_frame = None
        self.current_frame = None
        self.H = None
        self.ransac_thr = 4.0

        self.matcher = ESFeat(
            weights=self.weights_path,
            top_k=args.max_kpts,
            detection_threshold=0.02,
            m_size=model_size,
        )

        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self.font_scale = 0.9
        self.line_type = cv2.LINE_AA

    def put_text(self, canvas, text, org, font_face, font_scale, text_color, border_color, thickness, line_type):
        """Draw bordered text on an image canvas."""
        cv2.putText(
            img=canvas,
            text=text,
            org=org,
            fontFace=font_face,
            fontScale=font_scale,
            color=border_color,
            thickness=thickness + 2,
            lineType=line_type,
        )
        cv2.putText(
            img=canvas,
            text=text,
            org=org,
            fontFace=font_face,
            fontScale=font_scale,
            color=text_color,
            thickness=thickness,
            lineType=line_type,
        )

    def process(self):
        """Load query and gallery images, perform matching, and save/display results."""
        self.ref_frame = cv2.imread(self.args.query)
        self.current_frame = cv2.imread(self.args.gallery)

        if self.ref_frame is None:
            raise FileNotFoundError(f"Failed to read query image: {self.args.query}")
        if self.current_frame is None:
            raise FileNotFoundError(f"Failed to read gallery image: {self.args.gallery}")

        self.ref_frame = rotate_image(self.ref_frame, self.args.angle)

        self.width = self.ref_frame.shape[1] + self.current_frame.shape[1]
        self.height = max(self.ref_frame.shape[0], self.current_frame.shape[0])

        bottom_frame, p_img = self.match_and_draw(self.ref_frame, self.current_frame)

        suffix = f"_{self.model_size}" if self.args.model == "all" else ""
        matched_out = f"matched_result{suffix}.jpg"
        projected_out = f"projected_brightened_result{suffix}.jpg"
        cv2.imwrite(matched_out, bottom_frame)
        cv2.imwrite(projected_out, p_img)
        print(f"Saved match visualization to: {matched_out}")
        print(f"Saved projected overlay to: {projected_out}")

        if not self.args.no_display:
            window_name = f"ESFeat-{self.model_size.upper()} Matching"
            cv2.namedWindow(window_name, flags=cv2.WINDOW_GUI_NORMAL)
            cv2.resizeWindow(window_name, self.width, self.height)
            cv2.imshow(window_name, bottom_frame)
            cv2.imshow("Projected & Brightened", p_img)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

    def match_and_draw(self, ref_frame, current_frame):
        """Extract features, match descriptors, estimate homography, and draw inliers."""
        t0 = time.time()
        points1, points2 = self.matcher.match_esfeat(
            ref_frame,
            current_frame,
            top_k=self.args.max_kpts,
            min_cossim=self.args.min_cossim,
        )
        match_time = time.time() - t0
        print(
            f"[ESFeat-{self.model_size.upper()}] Matching time: {match_time:.4f}s "
            f"(putative matches: {len(points1)})"
        )

        if len(points1) > 3 and len(points2) > 3:
            t_homography = time.time()
            self.H, inliers = cv2.findHomography(
                points1,
                points2,
                cv2.USAC_MAGSAC,
                ransacReprojThreshold=self.ransac_thr,
                maxIters=2000,
                confidence=0.995,
            )
            inliers = inliers.flatten() > 0
            print(
                f"[ESFeat-{self.model_size.upper()}] Homography estimation time: "
                f"{time.time() - t_homography:.4f}s (inliers: {int(np.sum(inliers))})"
            )

            kp1 = [cv2.KeyPoint(float(p[0]), float(p[1]), 5) for p in points1[inliers]]
            kp2 = [cv2.KeyPoint(float(p[0]), float(p[1]), 5) for p in points2[inliers]]
            good_matches = [cv2.DMatch(i, i, 0) for i in range(len(kp1))]

            ref_projected = cv2.warpPerspective(
                ref_frame,
                self.H,
                (current_frame.shape[1], current_frame.shape[0]),
            )
            matched_frame = cv2.drawMatches(
                ref_frame,
                kp1,
                current_frame,
                kp2,
                good_matches,
                None,
                matchColor=(0, 200, 0),
                flags=2,
            )
        else:
            return ref_frame, current_frame

        project_img = perspective_draw(ref_projected, current_frame)
        color = (240, 89, 169)

        self.put_text(
            canvas=matched_frame,
            text=f"ESFeat-{self.model_size.upper()} Matches: {len(good_matches)}",
            org=(10, 30),
            font_face=self.font,
            font_scale=self.font_scale,
            text_color=(0, 0, 0),
            border_color=color,
            thickness=1,
            line_type=self.line_type,
        )

        return matched_frame, project_img


if __name__ == "__main__":
    args = argparser()
    models_to_run = ["l", "m", "s"] if args.model == "all" else [args.model]
    for m_size in models_to_run:
        w_path = args.weights if (args.weights and len(models_to_run) == 1) else DEFAULT_WEIGHTS[m_size]
        demo = MatchingDemo(args=args, model_size=m_size, weights_path=w_path)
        demo.process()
