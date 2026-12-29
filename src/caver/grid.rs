use lin_alg::f32::Vec3;

use super::Ball;

pub(super) struct Grid {
    pub origin: Vec3,
    pub step: f32,
    pub dims: [usize; 3],
    pub values: Vec<f32>,
}

impl Grid {
    pub fn new(
        balls: impl Iterator<Item = Ball>,
        step: f32,
        pad: f32,
        max: usize,
    ) -> Result<Self, String> {
        let mut lo = [f32::MAX; 3];
        let mut hi = [f32::MIN; 3];

        for ball in balls {
            let p = ball.center.to_arr();
            for i in 0..3 {
                lo[i] = lo[i].min(p[i] - ball.radius - pad);
                hi[i] = hi[i].max(p[i] + ball.radius + pad);
            }
        }

        let dims: [usize; 3] =
            std::array::from_fn(|i| ((hi[i] - lo[i]) / step).ceil() as usize + 1);
        let size = dims.iter().fold(1usize, |n, &d| n.saturating_mul(d));
        if size > max || dims.iter().any(|&n| n < 3) {
            return Err(format!(
                "Grid too large ({} × {} × {}). Use coarser spacing or a smaller structure.",
                dims[0], dims[1], dims[2]
            ));
        }

        Ok(Self {
            origin: Vec3::new(lo[0], lo[1], lo[2]),
            step,
            dims,
            values: vec![pad; size],
        })
    }

    pub fn coords(&self, i: usize) -> [usize; 3] {
        let [nx, ny, _] = self.dims;

        [i % nx, i / nx % ny, i / (nx * ny)]
    }

    pub fn position(&self, i: usize) -> Vec3 {
        let [x, y, z] = self.coords(i);

        self.origin + Vec3::new(x as f32, y as f32, z as f32) * self.step
    }

    pub fn nearest(&self, p: Vec3) -> usize {
        let [x, y, z] = ((p - self.origin) / self.step)
            .to_arr()
            .map(|v| v.round() as usize);
        let [nx, ny, nz] = self.dims;

        x.min(nx - 1) + nx * (y.min(ny - 1) + ny * z.min(nz - 1))
    }

    /// Update a narrow band around a ball with its signed distance.
    pub fn paint(&mut self, ball: Ball, band: f32, mut update: impl FnMut(&mut f32, f32)) {
        let p = ball.center - self.origin;
        let extent = ball.radius + band;
        let limit = extent * extent;
        let [nx, ny, nz] = self.dims;
        let [x0, y0, z0] = ((p - Vec3::splat(extent)) / self.step)
            .to_arr()
            .map(|v| v.ceil() as usize);
        let [x1, y1, z1] = ((p + Vec3::splat(extent)) / self.step)
            .to_arr()
            .map(|v| v.floor() as usize);

        for z in z0..=z1.min(nz - 1) {
            let dz = (z as f32 * self.step - p.z).powi(2);
            for y in y0..=y1.min(ny - 1) {
                let d = dz + (y as f32 * self.step - p.y).powi(2);
                if d > limit {
                    continue;
                }

                let base = nx * (y + z * ny);
                for x in x0..=x1.min(nx - 1) {
                    let d2 = d + (x as f32 * self.step - p.x).powi(2);
                    if d2 <= limit {
                        update(&mut self.values[base + x], d2.sqrt() - ball.radius);
                    }
                }
            }
        }
    }

    pub fn flood(&self, start: usize, pass: impl Fn(f32) -> bool) -> Vec<bool> {
        let mut seen = vec![false; self.values.len()];
        let mut stack = vec![start];
        seen[start] = true;
        let [nx, ny, _] = self.dims;

        while let Some(i) = stack.pop() {
            let xyz = self.coords(i);
            for (axis, stride) in [1, nx, nx * ny].into_iter().enumerate() {
                let mut check = |j: usize| {
                    if !seen[j] && pass(self.values[j]) {
                        seen[j] = true;
                        stack.push(j);
                    }
                };

                if xyz[axis] > 0 {
                    check(i - stride);
                }
                if xyz[axis] + 1 < self.dims[axis] {
                    check(i + stride);
                }
            }
        }

        seen
    }
}
