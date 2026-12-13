import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

export const LIGHTING = {
  studio: { label: 'Studio', environment: 1.0, key: 2.2, keyAt: [3, 5, 4], fill: 0.5, exposure: 1.0, tint: 0xffffff },
  daylight: { label: 'Daylight', environment: 0.7, key: 3.4, keyAt: [-4, 7, 2], fill: 0.25, exposure: 1.05, tint: 0xfff2dc },
  rim: { label: 'Rim', environment: 0.25, key: 3.8, keyAt: [-3, 3, -5], fill: 0.9, exposure: 1.1, tint: 0xdfe8ff },
  flat: { label: 'Flat (albedo check)', environment: 1.6, key: 0.0, keyAt: [0, 5, 0], fill: 0.0, exposure: 1.0, tint: 0xffffff },
};

export class Viewer {
  constructor(canvas) {
    this.canvas = canvas;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, preserveDrawingBuffer: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.localClippingEnabled = true;
    this.clock = new THREE.Clock();
    this.tickers = new Set();
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(32, 1, 0.01, 1000);
    this.camera.position.set(2.4, 1.4, 3.2);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.autoRotate = true;
    this.controls.autoRotateSpeed = 1.2;
    const pmrem = new THREE.PMREMGenerator(this.renderer);
    this.scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    this.key = new THREE.DirectionalLight(0xffffff, 2.2);
    this.fill = new THREE.HemisphereLight(0xffffff, 0x30343c, 0.5);
    this.scene.add(this.key, this.fill);
    this.grid = new THREE.GridHelper(4, 40, 0x4a505c, 0x2a2f37);
    this.grid.material.transparent = true;
    this.grid.material.opacity = 0.75;
    this.scene.add(this.grid);
    this.box = null;
    this.model = null;
    this.wire = false;
    this.bounded = false;
    this.loader = new GLTFLoader();
    this.ready = false;
    this.failure = null;
    this.setLighting('studio');
    new ResizeObserver(() => this.resize()).observe(canvas.parentElement);
    this.resize();
    this.renderer.setAnimationLoop(() => this.frame());
  }

  resize() {
    const { clientWidth: wide, clientHeight: tall } = this.canvas.parentElement;
    if (!wide || !tall) return;
    this.renderer.setSize(wide, tall, false);
    this.camera.aspect = wide / tall;
    this.camera.updateProjectionMatrix();
  }

  frame() {
    const delta = Math.min(this.clock.getDelta(), 0.25);
    for (const tick of [...this.tickers]) tick(delta);
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }

  setLighting(name) {
    this.lighting = LIGHTING[name] ? name : 'studio';
    const look = LIGHTING[this.lighting];
    const reach = this.reach || 1;
    this.scene.environmentIntensity = look.environment;
    this.key.intensity = look.key;
    this.key.color.set(look.tint);
    this.key.position.set(...look.keyAt.map((value) => value * reach));
    this.fill.intensity = look.fill;
    this.renderer.toneMappingExposure = look.exposure;
  }

  setSpin(on) { this.controls.autoRotate = on; }

  setGrid(on) { this.grid.visible = on; }

  setBounds(on) {
    this.bounded = on;
    if (this.box) this.box.visible = on;
  }

  setWireframe(on) {
    this.wire = on;
    if (!this.model) return;
    this.model.traverse((node) => {
      if (node.isMesh) for (const material of [].concat(node.material)) material.wireframe = on;
    });
  }

  clear() {
    for (const thing of [this.model, this.box]) {
      if (!thing) continue;
      this.scene.remove(thing);
      thing.traverse?.((node) => {
        node.geometry?.dispose();
        for (const material of [].concat(node.material || [])) {
          for (const value of Object.values(material)) if (value?.isTexture) value.dispose();
          material.dispose();
        }
      });
    }
    this.model = this.box = null;
  }

  ground(reach) {
    const step = 10 ** Math.floor(Math.log10(reach));
    const shown = this.grid.visible;
    this.scene.remove(this.grid);
    this.grid.geometry.dispose();
    this.grid.material.dispose();
    this.grid = new THREE.GridHelper(step * 40, 40, 0x4a505c, 0x2a2f37);
    this.grid.material.transparent = true;
    this.grid.material.opacity = 0.75;
    this.grid.visible = shown;
    this.scene.add(this.grid);
    this.reach = reach;
    this.setLighting(this.lighting);
  }

  frameOn(centre, reach, keep = 0) {
    const distance = reach / Math.sin(THREE.MathUtils.degToRad(this.camera.fov / 2)) * 1.15;
    const toward = keep ? this.camera.position.clone().sub(this.controls.target).normalize() : new THREE.Vector3(0.55, 0.32, 0.77).normalize();
    this.controls.target.copy(centre);
    this.camera.position.copy(centre).add(toward.multiplyScalar(distance));
    this.camera.near = distance / 100;
    this.camera.far = distance * 100;
    this.camera.updateProjectionMatrix();
    this.ground(reach);
  }

  rescale(anchor, factor) {
    this.camera.position.multiplyScalar(factor).add(anchor);
    this.controls.target.multiplyScalar(factor).add(anchor);
    this.camera.near *= factor;
    this.camera.far *= factor;
    this.camera.updateProjectionMatrix();
    this.controls.update();
    this.ground((this.reach || 1) * factor);
  }

  adopt(model, frame = false) {
    this.clear();
    this.model = model;
    this.scene.add(model);
    const bounds = new THREE.Box3().setFromObject(model);
    const size = bounds.getSize(new THREE.Vector3());
    const reach = Math.max(size.length() / 2, 1e-4);
    this.box = new THREE.Box3Helper(bounds, 0xe8a04c);
    this.box.visible = this.bounded;
    this.scene.add(this.box);
    if (frame) this.frameOn(bounds.getCenter(new THREE.Vector3()), reach);
    else this.ground(reach);
    this.setWireframe(this.wire);
    let triangles = 0;
    model.traverse((node) => {
      if (node.isMesh) triangles += (node.geometry.index ? node.geometry.index.count : node.geometry.attributes.position.count) / 3;
    });
    this.ready = true;
    return { triangles, size: size.toArray(), min: bounds.min.toArray(), max: bounds.max.toArray() };
  }

  async load(url) {
    this.ready = false;
    this.failure = null;
    try {
      const gltf = await this.loader.loadAsync(url);
      return this.adopt(gltf.scene, true);
    } catch (problem) {
      this.failure = String(problem?.message || problem);
      throw problem;
    }
  }
}
