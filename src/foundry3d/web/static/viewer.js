import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

const LIGHT = { environment: 1.0, key: 2.2, keyAt: [3, 5, 4], fill: 0.5, exposure: 1.0 };
const GRID = { lines: 40, centre: 0x323742, cells: 0x1e222a, opacity: 0.26 };
const LIFT = 0.14;
const ORBIT = { LEFT: THREE.MOUSE.ROTATE, MIDDLE: THREE.MOUSE.DOLLY, RIGHT: THREE.MOUSE.PAN };
const BRUSHING = { LEFT: THREE.MOUSE.PAN, MIDDLE: THREE.MOUSE.DOLLY, RIGHT: THREE.MOUSE.ROTATE };

export class Viewer {
  constructor(canvas) {
    this.canvas = canvas;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, preserveDrawingBuffer: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = LIGHT.exposure;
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
    this.controls.addEventListener('start', () => { this.controls.autoRotate = false; });
    const pmrem = new THREE.PMREMGenerator(this.renderer);
    this.scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    this.scene.environmentIntensity = LIGHT.environment;
    this.key = new THREE.DirectionalLight(0xffffff, LIGHT.key);
    this.fill = new THREE.HemisphereLight(0xffffff, 0x30343c, LIGHT.fill);
    this.scene.add(this.key, this.fill);
    this.grid = null;
    this.model = null;
    this.loader = new GLTFLoader();
    this.ready = false;
    this.failure = null;
    this.ground(1);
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

  spin() { this.controls.autoRotate = true; }

  getCameraState() {
    const inverse = new THREE.Matrix4();
    if (this.model) {
      this.model.updateMatrixWorld(true);
      inverse.copy(this.model.matrixWorld).invert();
    }
    return {
      position: this.camera.position.clone().applyMatrix4(inverse).toArray(),
      target: this.controls.target.clone().applyMatrix4(inverse).toArray(),
      up: this.camera.up.clone().transformDirection(inverse).toArray(),
      fov: this.camera.fov,
      aspect: this.camera.aspect,
    };
  }

  setOrbitEnabled(on) { this.controls.enabled = on; }

  setBrushing(on) {
    if (on) this.controls.autoRotate = false;
    this.controls.enableDamping = !on;
    this.controls.mouseButtons = { ...(on ? BRUSHING : ORBIT) };
  }

  clear() {
    if (!this.model) return;
    this.scene.remove(this.model);
    this.model.traverse((node) => {
      node.geometry?.dispose();
      for (const material of [].concat(node.material || [])) {
        for (const value of Object.values(material)) if (value?.isTexture) value.dispose();
        material.dispose();
      }
    });
    this.model = null;
  }

  ground(reach) {
    const step = 10 ** Math.floor(Math.log10(reach));
    if (this.grid) {
      this.scene.remove(this.grid);
      this.grid.geometry.dispose();
      this.grid.material.dispose();
    }
    this.grid = new THREE.GridHelper(step * GRID.lines, GRID.lines, GRID.centre, GRID.cells);
    this.grid.material.transparent = true;
    this.grid.material.opacity = GRID.opacity;
    this.grid.material.depthWrite = false;
    this.scene.add(this.grid);
    this.reach = reach;
    this.key.position.set(...LIGHT.keyAt.map((value) => value * reach));
  }

  frameOn(centre, reach, keep = 0) {
    const distance = reach / Math.sin(THREE.MathUtils.degToRad(this.camera.fov / 2)) * 1.15;
    const toward = keep ? this.camera.position.clone().sub(this.controls.target).normalize() : new THREE.Vector3(0.55, 0.32, 0.77).normalize();
    const aim = centre.clone();
    aim.y -= reach * LIFT;
    this.controls.target.copy(aim);
    this.camera.position.copy(aim).add(toward.multiplyScalar(distance));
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

  adopt(model, frame = false, spin = true) {
    this.clear();
    this.model = model;
    this.scene.add(model);
    const bounds = new THREE.Box3().setFromObject(model);
    const size = bounds.getSize(new THREE.Vector3());
    const reach = Math.max(size.length() / 2, 1e-4);
    if (frame) this.frameOn(bounds.getCenter(new THREE.Vector3()), reach);
    else this.ground(reach);
    if (spin) this.spin();
    let triangles = 0;
    model.traverse((node) => {
      if (node.isMesh) triangles += (node.geometry.index ? node.geometry.index.count : node.geometry.attributes.position.count) / 3;
    });
    this.ready = true;
    return { triangles, size: size.toArray(), min: bounds.min.toArray(), max: bounds.max.toArray() };
  }

  async load(url, frame = true) {
    this.ready = false;
    this.failure = null;
    if (frame) this.spin();
    try {
      const gltf = await this.loader.loadAsync(url);
      return this.adopt(gltf.scene, frame, frame);
    } catch (problem) {
      this.failure = String(problem?.message || problem);
      throw problem;
    }
  }
}
