import * as THREE from 'three';

const ACCENT = 0x6b9eff;
const CLAY = 0x978d81;
const VOXEL_TINT = 0x4b78d6;
const VOXEL_GLOW = 0x1d3a7a;
const VOXEL_COVER = 0.82;
const BREATH_SPEED = 2.4;
const BREATH_DEPTH = 0.55;
const CARD_LIFT = 0.04;
const CARD_ZOOM = 1.7;
const SWEEP_KINDS = new Set(['clay', 'painted', 'final']);
const PACE = { reference: 1.3, cutout: 1.5, points: 1.8, voxels: 2.0, clay: 2.2, painted: 2.2, final: 2.0 };

const CARD_VERTEX = `
varying vec2 vUv;
void main() {
  vUv = uv;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}`;

const CARD_FRAGMENT = `
uniform sampler2D reference;
uniform sampler2D cutout;
uniform float reveal;
uniform float dissolve;
uniform float opacity;
uniform float time;
uniform vec3 glow;
varying vec2 vUv;
float grain(vec2 cell) { return fract(sin(dot(cell, vec2(127.1, 311.7))) * 43758.5453); }
void main() {
  vec4 full = texture2D(reference, vUv);
  float subject = texture2D(cutout, vUv).a;
  float cell = grain(floor(vUv * 110.0));
  float gone = smoothstep(cell * 0.75, cell * 0.75 + 0.25, dissolve);
  float cover = mix(1.0, subject, gone);
  float edge = 1.0 - vUv.y;
  float shown = 1.0 - step(reveal, edge);
  float band = smoothstep(0.03, 0.0, abs(edge - reveal)) * (1.0 - step(0.999, reveal));
  float lines = mix(0.86 + 0.14 * sin(vUv.y * 620.0 + time * 5.0), 1.0, smoothstep(0.75, 1.0, reveal));
  float ember = gone * (1.0 - gone) * 4.0 * (1.0 - subject);
  vec3 colour = full.rgb * lines + glow * (band * 0.9 + ember * 0.45);
  gl_FragColor = vec4(colour, clamp(cover * shown + band, 0.0, 1.0) * opacity);
  #include <colorspace_fragment>
}`;

const ease = (t) => (t < 0.5 ? 4 * t * t * t : 1 - ((-2 * t + 2) ** 3) / 2);
const out = (t) => 1 - (1 - t) ** 3;

function blank() {
  const texture = new THREE.DataTexture(new Uint8Array([255, 255, 255, 255]), 1, 1);
  texture.needsUpdate = true;
  return texture;
}

function materialsOf(object) {
  const found = new Set();
  object.traverse((node) => { for (const material of [].concat(node.material || [])) found.add(material); });
  return [...found];
}

function release(object) {
  object.traverse((node) => {
    node.geometry?.dispose();
    for (const material of [].concat(node.material || [])) {
      for (const value of Object.values(material)) if (value?.isTexture) value.dispose();
      for (const uniform of Object.values(material.uniforms || {})) if (uniform.value?.isTexture) uniform.value.dispose();
      material.dispose();
    }
  });
}

export class Materializer {
  constructor(viewer, report = () => {}) {
    this.viewer = viewer;
    this.report = report;
    this.session = 0;
    this.active = false;
    this.root = null;
    this.chain = Promise.resolve();
    this.textures = new THREE.TextureLoader();
    this.quick = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches ? 0.25 : 1;
  }

  begin() {
    this.cancel();
    this.session += 1;
    this.active = true;
    this.viewer.clear();
    this.root = new THREE.Group();
    this.frame = new THREE.Group();
    this.root.add(this.frame);
    this.viewer.scene.add(this.root);
    this.viewer.frameOn(new THREE.Vector3(0, 0.5, 0), 0.86, 1);
    this.above = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0);
    this.below = new THREE.Plane(new THREE.Vector3(0, -1, 0), 0);
    this.ring = new THREE.LineLoop(
      new THREE.BufferGeometry().setFromPoints([[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([x, z]) => new THREE.Vector3(x * 0.62, 0, z * 0.62))),
      new THREE.LineBasicMaterial({ color: ACCENT, transparent: true, opacity: 0.9 }),
    );
    this.ring.visible = false;
    this.root.add(this.ring);
    this.card = this.layer = this.fit = this.measured = null;
    this.chain = Promise.resolve();
    this.done = [];
    return this.session;
  }

  cancel() {
    this.session += 1;
    this.active = false;
    if (this.root) {
      this.viewer.scene.remove(this.root);
      release(this.root);
    }
    if (this.pending) {
      this.pending.parent?.remove(this.pending);
      release(this.pending);
    }
    this.root = this.card = this.layer = this.pending = null;
  }

  step(entry, dwell = 0) {
    const session = this.session;
    this.chain = this.chain.then(async () => {
      if (session !== this.session) return;
      this.report({ ...entry, settled: false });
      try {
        await this[entry.kind](entry, session);
      } catch (problem) {
        if (session === this.session) this.report({ ...entry, settled: false, problem: String(problem?.message || problem) });
        return;
      }
      if (session !== this.session) return;
      this.done.push(entry.kind);
      this.report({ ...entry, settled: true });
      if (dwell) await this.wait(dwell, session);
    });
    return this.chain;
  }

  idle() { return this.chain; }

  wait(seconds, session) {
    return this.tween(seconds, session, () => {});
  }

  tween(seconds, session, update) {
    const span = Math.max(seconds * this.quick, 0.05);
    return new Promise((resolve) => {
      let spent = 0;
      const tick = (delta) => {
        if (session !== this.session) {
          this.viewer.tickers.delete(tick);
          return resolve(false);
        }
        spent += delta;
        const t = Math.min(spent / span, 1);
        update(t);
        if (t >= 1) {
          this.viewer.tickers.delete(tick);
          resolve(true);
        }
      };
      this.viewer.tickers.add(tick);
    });
  }

  level(height) {
    const world = this.root.position.y + height * this.root.scale.y;
    this.above.constant = -world;
    this.below.constant = world;
    this.ring.position.y = height;
  }

  clip(object, plane) {
    for (const material of materialsOf(object)) {
      material.clippingPlanes = plane ? [plane] : null;
      material.needsUpdate = true;
    }
  }

  fade(object, opacity) {
    for (const material of materialsOf(object)) {
      if (material.uniforms?.opacity) material.uniforms.opacity.value = opacity;
      else {
        material.transparent = true;
        material.opacity = opacity * (material.userData.full ?? 1);
      }
    }
  }

  retire(object) {
    if (!object) return;
    object.parent?.remove(object);
    release(object);
  }

  async picture(url) {
    const texture = await this.textures.loadAsync(url);
    texture.colorSpace = THREE.SRGBColorSpace;
    texture.anisotropy = 4;
    return texture;
  }

  async reference(entry, session) {
    const texture = await this.picture(entry.url);
    if (session !== this.session) return texture.dispose();
    this.retire(this.card);
    const aspect = texture.image.width / texture.image.height;
    const material = new THREE.ShaderMaterial({
      vertexShader: CARD_VERTEX,
      fragmentShader: CARD_FRAGMENT,
      transparent: true,
      side: THREE.DoubleSide,
      depthWrite: false,
      toneMapped: false,
      uniforms: { reference: { value: texture }, cutout: { value: blank() }, reveal: { value: 0 }, dissolve: { value: 0 }, opacity: { value: 1 }, time: { value: 0 }, glow: { value: new THREE.Color(ACCENT) } },
    });
    this.card = new THREE.Mesh(new THREE.PlaneGeometry(aspect, 1), material);
    this.card.position.set(0, 0.5 + CARD_LIFT, 0);
    this.card.userData.aspect = aspect;
    this.card.onBeforeRender = () => { material.uniforms.time.value = performance.now() / 1000; };
    this.root.add(this.card);
    this.layer = this.card;
    await this.tween(PACE.reference, session, (t) => { material.uniforms.reveal.value = ease(t) * 1.04; });
  }

  async cutout(entry, session) {
    if (!this.card) await this.reference(entry, session);
    if (session !== this.session || !this.card) return;
    const texture = await this.picture(entry.url);
    if (session !== this.session) return texture.dispose();
    const uniforms = this.card.material.uniforms;
    uniforms.cutout.value.dispose();
    uniforms.cutout.value = texture;
    uniforms.reveal.value = 1.04;
    const [left, top, right, bottom] = entry.box || [0, 0, 1, 1];
    const zoom = Math.min(1 / Math.max(bottom - top, 0.05), CARD_ZOOM);
    const from = { scale: this.card.scale.x, at: this.card.position.clone() };
    const to = new THREE.Vector3(-((left + right) / 2 - 0.5) * this.card.userData.aspect * zoom, 0.5 + ((top + bottom) / 2 - 0.5) * zoom, 0);
    await this.tween(PACE.cutout, session, (t) => {
      uniforms.dissolve.value = t;
      this.card.scale.setScalar(THREE.MathUtils.lerp(from.scale, zoom, ease(t)));
      this.card.position.lerpVectors(from.at, to, ease(t));
    });
  }

  async points(entry, session) {
    const gltf = await this.viewer.loader.loadAsync(entry.url);
    if (session !== this.session) return release(gltf.scene);
    let source = null;
    gltf.scene.traverse((node) => { if (node.isPoints) source = node; });
    if (!source) throw new Error('the depth preview holds no points');
    const cloud = new THREE.Points(source.geometry, new THREE.PointsMaterial({ size: 0.017, vertexColors: true, sizeAttenuation: true, transparent: true, opacity: 0, toneMapped: false }));
    cloud.scale.z = 0.01;
    this.root.add(cloud);
    const previous = this.layer;
    await this.tween(PACE.points, session, (t) => {
      cloud.material.opacity = Math.min(t * 2.5, 1);
      cloud.scale.z = THREE.MathUtils.lerp(0.01, 1, ease(Math.max(0, (t - 0.25) / 0.75)));
      if (previous) this.fade(previous, 1 - out(Math.min(t * 1.6, 1)));
    });
    if (session !== this.session) return;
    this.retire(previous);
    if (previous === this.card) this.card = null;
    this.layer = cloud;
  }

  place(low, high) {
    const tall = Math.max(high.y - low.y, 1e-6);
    this.fit = { scale: 1 / tall, offset: new THREE.Vector3(-(low.x + high.x) / 2 / tall, -low.y / tall, -(low.z + high.z) / 2 / tall) };
    this.frame.scale.setScalar(this.fit.scale);
    this.frame.position.copy(this.fit.offset);
  }

  async voxels(entry, session) {
    const response = await fetch(entry.url);
    if (!response.ok) throw new Error(`voxel preview failed (${response.status})`);
    const layout = await response.json();
    if (session !== this.session) return;
    const side = layout.resolution;
    const size = 1 / side;
    const cells = layout.cells;
    const low = new THREE.Vector3(Infinity, Infinity, Infinity);
    const high = new THREE.Vector3(-Infinity, -Infinity, -Infinity);
    const centres = cells.map(([x, y, z]) => new THREE.Vector3((x + 0.5) * size - 0.5, (y + 0.5) * size - 0.5, (z + 0.5) * size - 0.5));
    for (const centre of centres) {
      low.min(centre);
      high.max(centre);
    }
    low.subScalar(size / 2);
    high.addScalar(size / 2);
    this.place(low, high);
    const material = new THREE.MeshStandardMaterial({ color: VOXEL_TINT, emissive: VOXEL_GLOW, emissiveIntensity: 0.5, roughness: 0.55, metalness: 0.0, transparent: true, opacity: VOXEL_COVER });
    material.userData.full = VOXEL_COVER;
    const cubes = new THREE.InstancedMesh(new THREE.BoxGeometry(size * 0.84, size * 0.84, size * 0.84), material, cells.length);
    cubes.frustumCulled = false;
    const rise = centres.map((centre) => (centre.y - low.y) / Math.max(high.y - low.y, 1e-6));
    const matrix = new THREE.Matrix4();
    const scale = new THREE.Vector3();
    const still = new THREE.Quaternion();
    const settle = (progress) => {
      for (let k = 0; k < centres.length; k += 1) {
        const grown = THREE.MathUtils.clamp((progress * 1.25 - rise[k]) / 0.25, 0, 1);
        scale.setScalar(grown === 0 ? 1e-4 : out(grown));
        matrix.compose(centres[k], still, scale);
        cubes.setMatrixAt(k, matrix);
      }
      cubes.instanceMatrix.needsUpdate = true;
    };
    settle(0);
    this.frame.add(cubes);
    const previous = this.layer;
    await this.tween(PACE.voxels, session, (t) => {
      settle(t);
      if (previous) this.fade(previous, 1 - out(Math.min(t * 1.3, 1)));
    });
    if (session !== this.session) return;
    this.retire(previous);
    if (previous === this.card) this.card = null;
    this.layer = cubes;
    this.breathe(cubes, material, session);
  }

  breathe(cubes, material, session) {
    if (this.quick < 1) return;
    const rest = material.emissiveIntensity;
    let spent = 0;
    const tick = (delta) => {
      if (session !== this.session || this.layer !== cubes) {
        material.emissiveIntensity = rest;
        this.viewer.tickers.delete(tick);
        return;
      }
      spent += delta;
      const wave = 0.5 - 0.5 * Math.cos(spent * BREATH_SPEED);
      material.emissiveIntensity = rest + BREATH_DEPTH * wave;
    };
    this.viewer.tickers.add(tick);
  }

  async sweep(incoming, session, seconds) {
    const previous = this.layer;
    const cardBefore = previous && previous === this.card;
    this.clip(incoming, this.below);
    if (previous && !cardBefore) this.clip(previous, this.above);
    this.level(0);
    this.ring.visible = true;
    await this.tween(seconds, session, (t) => {
      this.level(ease(t) * 1.02);
      this.ring.material.opacity = 0.9 * (1 - Math.max(0, (t - 0.85) / 0.15));
      if (cardBefore) this.fade(previous, 1 - out(Math.min(t * 1.6, 1)));
    });
    if (session !== this.session) return false;
    this.ring.visible = false;
    this.clip(incoming, null);
    this.retire(previous);
    if (cardBefore) this.card = null;
    this.layer = incoming;
    return true;
  }

  async sculpt(entry, session, dress) {
    const gltf = await this.viewer.loader.loadAsync(entry.url);
    if (session !== this.session) return release(gltf.scene);
    const model = gltf.scene;
    model.traverse((node) => {
      if (!node.isMesh) return;
      if (!node.geometry.attributes.normal) node.geometry.computeVertexNormals();
      dress(node);
    });
    if (!this.fit) {
      const bounds = new THREE.Box3().setFromObject(model);
      this.place(bounds.min, bounds.max);
    }
    this.frame.add(model);
    await this.sweep(model, session, PACE[entry.kind]);
  }

  clay(entry, session) {
    return this.sculpt(entry, session, (node) => {
      for (const material of [].concat(node.material)) material.dispose();
      node.material = new THREE.MeshStandardMaterial({ color: CLAY, roughness: 0.82, metalness: 0.0, side: THREE.DoubleSide });
    });
  }

  painted(entry, session) {
    return this.sculpt(entry, session, (node) => {
      for (const material of [].concat(node.material)) {
        material.vertexColors = Boolean(node.geometry.attributes.color);
        material.roughness = 0.7;
        material.side = THREE.DoubleSide;
      }
    });
  }

  async final(entry, session) {
    const gltf = await this.viewer.loader.loadAsync(entry.url);
    if (session !== this.session) return release(gltf.scene);
    const model = gltf.scene;
    this.pending = model;
    const bounds = new THREE.Box3().setFromObject(model);
    const size = bounds.getSize(new THREE.Vector3());
    const centre = bounds.getCenter(new THREE.Vector3());
    const tall = Math.max(size.y, 1e-6);
    const anchor = new THREE.Vector3(centre.x, bounds.min.y, centre.z);
    this.viewer.rescale(anchor, tall);
    this.root.scale.setScalar(tall);
    this.root.position.copy(anchor);
    this.viewer.scene.add(model);
    const swept = await this.sweep(model, session, PACE.final);
    if (!swept) return;
    this.pending = null;
    this.viewer.scene.remove(this.root);
    release(this.root);
    this.root = this.layer = this.card = null;
    this.active = false;
    this.measured = this.viewer.adopt(model);
  }
}
