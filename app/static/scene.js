// 3D hero scene: an extruded "swoosh" ribbon floating in a particle field,
// with mouse parallax. Loaded as an ES module; Three.js is pulled from a CDN
// via dynamic import so a network/WebGL failure degrades gracefully (the CSS
// aurora background remains and nothing breaks).

(async () => {
  const canvas = document.getElementById("hero-canvas");
  if (!canvas) return;
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (reduce) return;

  let THREE;
  try {
    THREE = await import("https://unpkg.com/three@0.160.0/build/three.module.js");
  } catch (e) {
    console.warn("[scene] three.js failed to load — using CSS fallback.", e);
    return;
  }

  const renderer = new THREE.WebGLRenderer({ canvas, alpha: true, antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setSize(window.innerWidth, window.innerHeight);

  const scene = new THREE.Scene();
  scene.fog = new THREE.FogExp2(0x07080d, 0.035);

  const camera = new THREE.PerspectiveCamera(
    45, window.innerWidth / window.innerHeight, 0.1, 100);
  camera.position.set(0, 0, 9);

  // ---- swoosh shape (stylized ribbon) -> extruded to 3D
  const shape = new THREE.Shape();
  shape.moveTo(-2.4, 0.60);
  shape.bezierCurveTo(-1.1, -0.05, 0.7, -0.62, 2.6, 1.5);   // lower edge: tail → belly → tip
  shape.bezierCurveTo(0.6, 0.18, -0.9, 0.55, -2.4, 0.60);   // upper edge back to tail
  shape.closePath();

  const geo = new THREE.ExtrudeGeometry(shape, {
    depth: 0.55, bevelEnabled: true, bevelThickness: 0.12,
    bevelSize: 0.1, bevelSegments: 4, curveSegments: 48,
  });
  geo.center();

  const mat = new THREE.MeshStandardMaterial({
    color: 0x1a1d27, metalness: 0.92, roughness: 0.28,
    emissive: 0xff5a1f, emissiveIntensity: 0.18,
  });
  const swoosh = new THREE.Mesh(geo, mat);
  swoosh.scale.setScalar(1.25);

  // glowing wireframe overlay for a "scanned" look
  const wire = new THREE.LineSegments(
    new THREE.EdgesGeometry(geo, 25),
    new THREE.LineBasicMaterial({ color: 0x36e0ff, transparent: true, opacity: 0.22 }));
  swoosh.add(wire);

  const group = new THREE.Group();
  group.add(swoosh);
  group.rotation.set(0.1, -0.5, 0.05);
  scene.add(group);

  // ---- particle field
  const COUNT = 700;
  const positions = new Float32Array(COUNT * 3);
  for (let i = 0; i < COUNT; i++) {
    const r = 6 + Math.random() * 9;
    const t = Math.random() * Math.PI * 2;
    const p = Math.acos(2 * Math.random() - 1);
    positions[i * 3] = r * Math.sin(p) * Math.cos(t);
    positions[i * 3 + 1] = r * Math.sin(p) * Math.sin(t) * 0.6;
    positions[i * 3 + 2] = r * Math.cos(p) - 4;
  }
  const pGeo = new THREE.BufferGeometry();
  pGeo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  const particles = new THREE.Points(pGeo, new THREE.PointsMaterial({
    color: 0x9fd2ff, size: 0.05, transparent: true, opacity: 0.7,
    blending: THREE.AdditiveBlending, depthWrite: false,
  }));
  scene.add(particles);

  // ---- lights
  scene.add(new THREE.AmbientLight(0x404a66, 1.0));
  const key = new THREE.PointLight(0xff7a2f, 90, 40); key.position.set(5, 4, 6);
  const rim = new THREE.PointLight(0x36e0ff, 70, 40); rim.position.set(-6, -3, 4);
  const top = new THREE.DirectionalLight(0xffffff, 1.1); top.position.set(0, 6, 2);
  scene.add(key, rim, top);

  // ---- interaction (mouse parallax)
  const target = { x: 0, y: 0 };
  window.addEventListener("pointermove", (e) => {
    target.x = (e.clientX / window.innerWidth - 0.5) * 2;
    target.y = (e.clientY / window.innerHeight - 0.5) * 2;
  });

  window.addEventListener("resize", () => {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
  });

  let running = true;
  document.addEventListener("visibilitychange", () => { running = !document.hidden; });

  const clock = new THREE.Clock();
  function animate() {
    requestAnimationFrame(animate);
    if (!running) return;
    const t = clock.getElapsedTime();
    group.rotation.y += 0.0035;
    group.position.y = Math.sin(t * 0.7) * 0.18;
    particles.rotation.y = t * 0.02;
    particles.rotation.x = t * 0.01;
    // ease camera toward pointer for parallax
    camera.position.x += (target.x * 1.4 - camera.position.x) * 0.04;
    camera.position.y += (-target.y * 0.9 - camera.position.y) * 0.04;
    camera.lookAt(0, 0, 0);
    key.position.x = Math.sin(t * 0.5) * 6;
    key.position.z = Math.cos(t * 0.5) * 6;
    renderer.render(scene, camera);
  }
  animate();
})();
