# Theory: one point seen by a static camera and an oblique second camera

**Problem.** A point $P = (X, Y, Z)$ lies in the field of view of two cameras. Camera 1 is static. Camera 2 is placed some distance away (the baseline) and rotated obliquely with respect to camera 1. Derive how the image coordinates $(u_1, v_1)$ of $P$ in camera 1 relate to its image coordinates $(u_2, v_2)$ in camera 2, and state which quantities are fixed parameters, which are variables, and how each is obtained.

## 1. Assumptions and why they are reasonable

| # | Assumption | Justification |
|---|-------------------------------------|------------------------------------------------------------|
| A1 | Each camera follows the pinhole model once lens distortion is removed. | Step 1 calibration estimates the distortion coefficients; `cv2.undistortPoints` maps measured pixels to ideal pinhole pixels, so every equation below is applied to undistorted coordinates. |
| A2 | The world frame is the frame of camera 1: origin at its optical centre, $Z$ along its optical axis, $X$ right, $Y$ down. | Camera 1 is static, so it is the natural reference. Any other world frame only adds one more fixed rigid transform. |
| A3 | Both cameras are rigid bodies whose relative pose $(R, \mathbf t)$ does not change while the images are taken. | Camera 2 is "situated at a certain distance and orientation", that is, fixed. If it moved, $(R, \mathbf t)$ would simply become functions of time. |
| A4 | Intrinsics do not change during capture: fixed zoom, focus locked, same resolution. | Changing zoom or focus changes the focal length; phones allow focus/exposure lock. |
| A5 | $P$ is in front of both cameras: $Z_1 > 0$ and $Z_2 > 0$. | Stated in the problem ($P$ is in both fields of view). |
| A6 | Pixel axes are perpendicular (skew $s = 0$). | True for all modern sensors; OpenCV calibration assumes it by default. Skew is kept in $K$ below for generality. |
| A7 | Both images are taken at the same instant or the scene is static. | Otherwise the two images see different positions of $P$. |
| A8 | All lengths share one unit (metres). | Keeps $\mathbf t$, $P$ and depths consistent. |

## 2. Symbols

| Symbol | Meaning | Kind |
|--------------------------|------------------------------------------------------|--------------------|
| $P_1 = (X, Y, Z)^\top$ | the point in camera-1 (world) coordinates | variable (per point) |
| $P_2 = (X_2, Y_2, Z_2)^\top$ | the same point in camera-2 coordinates | variable (per point) |
| $\tilde{\mathbf x}_i = (u_i, v_i, 1)^\top$ | homogeneous pixel coordinates in camera $i$ | variable, measured |
| $Z_1 = Z,\; Z_2$ | depth of $P$ along each optical axis | variable, unknown scalar |
| $K_i$ | intrinsic matrix of camera $i$ | static parameter |
| $\mathbf d_i$ | lens distortion coefficients of camera $i$ | static parameter |
| $R$ | $3\times3$ rotation from camera-1 axes to camera-2 axes | static parameter |
| $\mathbf t$ | translation, camera-1 origin expressed in camera 2 | static parameter |
| $C_2 = -R^\top \mathbf t$ | centre of camera 2 in camera-1 coordinates; $\lVert C_2 \rVert$ is the baseline | static (derived) |

The intrinsic matrix of camera $i$ is

$$
K_i = \begin{pmatrix} f_{x,i} & s_i & c_{x,i} \\ 0 & f_{y,i} & c_{y,i} \\ 0 & 0 & 1 \end{pmatrix},
\qquad f_{x,i} = \frac{f_i}{p_x},\; f_{y,i} = \frac{f_i}{p_y}
$$

where $f_i$ is the focal length in millimetres, $p_x, p_y$ are the pixel pitches, $(c_{x,i}, c_{y,i})$ is the principal point and $s_i$ the skew (0 by A6).

## 3. Projection into camera 1

Camera 1 sits at the origin with identity orientation, so by perspective projection

$$
u_1 = f_{x,1}\frac{X}{Z} + s_1\frac{Y}{Z} + c_{x,1}, \qquad v_1 = f_{y,1}\frac{Y}{Z} + c_{y,1}.
$$

In homogeneous form, with $Z_1 = Z$:

$$
Z_1\,\tilde{\mathbf x}_1 = K_1 P_1 . \tag{1}
$$

$K_1$ is upper triangular with non-zero diagonal, hence invertible. Solving (1) for the point gives the **back-projection ray** of pixel $\tilde{\mathbf x}_1$:

$$
P_1 = Z_1\, K_1^{-1}\tilde{\mathbf x}_1 . \tag{2}
$$

One image fixes only the ray through the camera centre; the position along it (the depth $Z_1$) is unknown. This is why one camera alone needs extra information, such as the measured distance used in Step 2.

## 4. Rigid motion to camera 2 (oblique pose)

Camera 2 is translated by the baseline and rotated. A rotation can be written as yaw $\psi$ about $Y$, pitch $\theta$ about $X$ and roll $\phi$ about $Z$:

$$
R = R_z(\phi)\,R_x(\theta)\,R_y(\psi), \qquad
R_y(\psi) = \begin{pmatrix} \cos\psi & 0 & \sin\psi \\ 0 & 1 & 0 \\ -\sin\psi & 0 & \cos\psi \end{pmatrix}
$$

and similarly for $R_x$ and $R_z$. $R$ is orthonormal: $R^\top R = I$, $\det R = 1$. If camera 2's centre is at $C_2$ in camera-1 coordinates, a point's camera-2 coordinates are $P_2 = R\,(P_1 - C_2)$, which we write as

$$
P_2 = R\,P_1 + \mathbf t, \qquad \mathbf t = -R\,C_2 . \tag{3}
$$

## 5. Projection into camera 2

Applying the pinhole model of camera 2 to $P_2$:

$$
Z_2\,\tilde{\mathbf x}_2 = K_2 P_2 = K_2 \left(R\,P_1 + \mathbf t\right). \tag{4}
$$

## 6. The relationship between the two image points

Substitute the ray (2) into (4):

$$
Z_2\,\tilde{\mathbf x}_2 = Z_1\,K_2 R K_1^{-1}\,\tilde{\mathbf x}_1 + K_2\mathbf t .
$$

Define the **infinite homography** $H_\infty = K_2 R K_1^{-1}$ with rows $\mathbf h_1^\top, \mathbf h_2^\top, \mathbf h_3^\top$, and write $K_2\mathbf t = (a_1, a_2, a_3)^\top$. Because the last row of $K_2$ is $(0, 0, 1)$, $a_3 = t_z$ and $\mathbf h_3^\top = \mathbf r_3^\top K_1^{-1}$, where $\mathbf r_3^\top$ is the third row of $R$. The third component of the equation gives the depth in camera 2:

$$
Z_2 = Z_1\, \mathbf r_3^\top K_1^{-1}\tilde{\mathbf x}_1 + t_z . \tag{5}
$$

Dividing the first two components by it gives the image coordinates in camera 2 in terms of those in camera 1:

$$
u_2 = \frac{Z_1\,\mathbf h_1^\top\tilde{\mathbf x}_1 + a_1}{Z_1\,\mathbf h_3^\top\tilde{\mathbf x}_1 + t_z},
\qquad
v_2 = \frac{Z_1\,\mathbf h_2^\top\tilde{\mathbf x}_1 + a_2}{Z_1\,\mathbf h_3^\top\tilde{\mathbf x}_1 + t_z}. \tag{6}
$$

Equation (6) is the required relation. Reading it:

- The term $Z_1 H_\infty \tilde{\mathbf x}_1$ is caused by the **rotation** between the cameras. It does not depend on where $P$ is along the ray except through the common factor $Z_1$, which cancels when $\mathbf t = 0$.
- The term $K_2\mathbf t$ is the **parallax** caused by the baseline. Its effect shrinks as $Z_1$ grows: for $Z_1 \to \infty$, $\tilde{\mathbf x}_2 \simeq H_\infty \tilde{\mathbf x}_1$.
- With the static parameters known, $(u_2, v_2)$ is fixed by $(u_1, v_1)$ **and one scalar**, the depth $Z_1$. As $Z_1$ varies, $(u_2, v_2)$ traces a straight line in image 2, the epipolar line (section 7).

### Worked oblique case

Take a yaw-only rotation, $R = R_y(\psi)$, with camera 2 moved by $b$ along $X$, $C_2 = (b, 0, 0)^\top$, and zero skew. Then (3) gives

$$
P_2 = \begin{pmatrix} \cos\psi\,(X-b) + \sin\psi\,Z \\ Y \\ -\sin\psi\,(X-b) + \cos\psi\,Z \end{pmatrix}
$$

and, with $X = Z\,(u_1 - c_{x,1})/f_{x,1}$ and $Y = Z\,(v_1 - c_{y,1})/f_{y,1}$ from (2),

$$
u_2 = f_{x,2}\,\frac{\cos\psi\,(X-b) + \sin\psi\,Z}{-\sin\psi\,(X-b) + \cos\psi\,Z} + c_{x,2},
$$

$$
v_2 = f_{y,2}\,\frac{Y}{-\sin\psi\,(X-b) + \cos\psi\,Z} + c_{y,2}.
$$

For $\psi = 0$ and identical cameras this collapses to the familiar rectified stereo result $v_2 = v_1$ and $u_1 - u_2 = f b / Z$ (the disparity), which confirms the general form.

## 7. Removing the depth: the epipolar constraint

Multiply (4) by $K_2^{-1}$ and use normalised coordinates $\hat{\mathbf x}_i = K_i^{-1}\tilde{\mathbf x}_i$:

$$
Z_2\,\hat{\mathbf x}_2 = Z_1 R\,\hat{\mathbf x}_1 + \mathbf t .
$$

Take the cross product with $\mathbf t$ on the left, using $[\mathbf t]_\times \mathbf v = \mathbf t \times \mathbf v$ and $\mathbf t\times\mathbf t = 0$:

$$
Z_2\,[\mathbf t]_\times \hat{\mathbf x}_2 = Z_1\,[\mathbf t]_\times R\,\hat{\mathbf x}_1 .
$$

Take the dot product with $\hat{\mathbf x}_2$. The left side vanishes because $\mathbf t \times \hat{\mathbf x}_2$ is perpendicular to $\hat{\mathbf x}_2$, and $Z_1 > 0$ (A5), so

$$
\hat{\mathbf x}_2^\top E\,\hat{\mathbf x}_1 = 0, \qquad E = [\mathbf t]_\times R, \tag{7}
$$

$$
\tilde{\mathbf x}_2^\top F\,\tilde{\mathbf x}_1 = 0, \qquad F = K_2^{-\top}\,[\mathbf t]_\times R\,K_1^{-1}, \tag{8}
$$

with

$$
[\mathbf t]_\times = \begin{pmatrix} 0 & -t_z & t_y \\ t_z & 0 & -t_x \\ -t_y & t_x & 0 \end{pmatrix}.
$$

$E$ is the essential matrix (5 degrees of freedom) and $F$ the fundamental matrix (rank 2, 7 degrees of freedom). Equation (8) contains no depth: it is the relation between $(u_1, v_1)$ and $(u_2, v_2)$ that holds for **every** point, whatever its distance. Geometrically, $\boldsymbol\ell_2 = F\tilde{\mathbf x}_1$ is the epipolar line in image 2 on which $(u_2, v_2)$ must lie. All epipolar lines pass through the epipoles

$$
\mathbf e_1 \simeq K_1 C_2 = -K_1 R^\top\mathbf t, \qquad \mathbf e_2 \simeq K_2\mathbf t ,
$$

where $\mathbf e_1$ is camera 2's centre seen by camera 1 and $\mathbf e_2$ is camera 1's centre seen by camera 2.

## 8. Recovering the point (triangulation)

When both image points are measured, (6) can be solved for the depths. Rearranging the vector form of (6):

$$
\begin{pmatrix} H_\infty\tilde{\mathbf x}_1 & -\tilde{\mathbf x}_2 \end{pmatrix}
\begin{pmatrix} Z_1 \\ Z_2 \end{pmatrix} = -K_2\mathbf t . \tag{9}
$$

These are three equations in two unknowns. They are consistent for exact data and solved by least squares when the pixels are noisy. Then $P_1 = Z_1 K_1^{-1}\tilde{\mathbf x}_1$ from (2). This is how a second camera removes the need for the tape-measured distance of Step 2. A baseline of zero ($\mathbf t = 0$) makes the right-hand side vanish and the depth unrecoverable.

## 9. Special cases used as checks

| Case | Condition | Result |
|------------------|------------------------------------|----------------------------------------------|
| Pure rotation | $\mathbf t = 0$ (camera turned about its centre) | $\tilde{\mathbf x}_2 \simeq K_2 R K_1^{-1}\tilde{\mathbf x}_1$: a homography independent of depth (panoramas) |
| Planar scene | $P$ on the plane $\mathbf n^\top P_1 = d$ | $\mathbf t = \mathbf t\,\mathbf n^\top P_1/d$, so $\tilde{\mathbf x}_2 \simeq K_2\left(R + \mathbf t\,\mathbf n^\top / d\right)K_1^{-1}\tilde{\mathbf x}_1$ |
| Rectified stereo | $R = I$, $\mathbf t = (-b, 0, 0)^\top$, $K_1 = K_2$ | $v_2 = v_1$, $u_1 - u_2 = f b / Z$ |
| Distant point | $Z_1 \gg \lVert\mathbf t\rVert$ | $\tilde{\mathbf x}_2 \to H_\infty\tilde{\mathbf x}_1$ |

## 10. Static parameters, variables and how to obtain them

| Quantity | Count | How it is determined |
|----------------|----------|--------------------------------------------------------------------------|
| $K_1$, $\mathbf d_1$ | 4 (+1 skew) and 5 | Zhang calibration of camera 1 with a checkerboard (`cv2.calibrateCamera`, Step 1 of this assignment) |
| $K_2$, $\mathbf d_2$ | 4 (+1) and 5 | Same procedure for camera 2 |
| $R$, $\mathbf t$ | 3 + 3 | **Stereo calibration**: both cameras photograph the same checkerboard poses at the same time; `cv2.stereoCalibrate` (with the intrinsics fixed) returns $R$ and $\mathbf t$. Equivalently, if one board pose is seen as $(R_{1b}, \mathbf t_{1b})$ by camera 1 and $(R_{2b}, \mathbf t_{2b})$ by camera 2, then $R = R_{2b}R_{1b}^\top$ and $\mathbf t = \mathbf t_{2b} - R\,\mathbf t_{1b}$. Averaging over many poses reduces noise. |
| $R$, $\mathbf t$ without a board | 3 + 2, + scale | Match features between the two images, estimate $E$ with `cv2.findEssentialMat` (RANSAC) and decompose it with `cv2.recoverPose`. This gives $R$ and the direction of $\mathbf t$; its length comes from the tape-measured baseline $\lVert C_2\rVert$ or a known object size. |
| $E$, $F$ | 5, 7 | Computed from the above by (7) and (8), or estimated directly from at least 8 correspondences (`cv2.findFundamentalMat`) |
| $(u_1, v_1)$, $(u_2, v_2)$ | 2 + 2 per point | Measured in the images (feature detector or manual clicks), then undistorted with $\mathbf d_1$, $\mathbf d_2$ |
| $Z_1$, $Z_2$ | 1 + 1 per point | Unknown. Eliminated in (8), or solved for by triangulation (9) |
| $P = (X, Y, Z)$ | 3 per point | Output of triangulation, or the input when predicting $(u_2, v_2)$ with (6) |

Static parameters are fixed once the rig is built and are found **once** by calibration. Variables change from point to point.

A physical measurement of the baseline with a tape and of the angle with a protractor or the phone's IMU can serve as a rough initial guess for $(R, \mathbf t)$, but it is less accurate than calibration because the optical centre lies inside the phone and cannot be located by eye.

## 11. Numerical verification

`cvcore/stereo_theory.py` builds a random oblique rig (two different cameras, camera 2 rotated by yaw, pitch and roll and displaced by about 0.8 m), projects 50 random points into both cameras, and checks equations (5), (6), (8), (9) and the special cases of section 9 against direct projection and against OpenCV's 8-point estimate of $F$. Every relation agrees to about $10^{-12}$ pixels or metres, which is floating-point precision. Run `python -m cvcore.stereo_theory` or use the "Run the check" panel on the web page, which also prints a worked example with all intermediate values.

## Appendix: single-view measurement used in Step 2

For a flat object face parallel to the sensor at depth $Z$, (2) gives for each clicked, undistorted pixel

$$
X = Z\,\frac{u - c_x}{f_x}, \qquad Y = Z\,\frac{v - c_y}{f_y},
$$

so the real distance between two image points is $L = \sqrt{\Delta X^2 + \Delta Y^2}$, which for $f_x \approx f_y = f$ reduces to $L \approx Z\,\ell / f$ with $\ell$ the length in pixels. To first order the relative error is

$$
\frac{\sigma_L}{L} \approx \sqrt{\left(\frac{\sigma_Z}{Z}\right)^2 + \left(\frac{\sigma_f}{f}\right)^2 + \left(\frac{\sqrt2\,\sigma_{px}}{\ell}\right)^2 } .
$$

At $Z = 2.5$ m a 1 cm error in distance costs 0.4 %, while a 2 pixel click error on a 300 pixel edge costs about 0.9 %. Click accuracy therefore dominates for small objects, and the distance measurement dominates for large ones.
