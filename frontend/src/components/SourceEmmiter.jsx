import React, { useRef, useEffect, useMemo } from "react";
import { useFrame } from "@react-three/fiber";
import * as THREE from "three";
import gsap from "gsap";

// local helper: lat/lon -> Vector3 (keeps the component self-contained)
function latLonToVec3(lat, lon, radius = 100) {
  const phi = (90 - lat) * (Math.PI / 180);
  const theta = (lon + 180) * (Math.PI / 180);
  const x = -radius * Math.sin(phi) * Math.cos(theta);
  const z = radius * Math.sin(phi) * Math.sin(theta);
  const y = radius * Math.cos(phi);
  return new THREE.Vector3(x, y, z);
}

/**
 * SourceEmitter
 * Props:
 *  - lat, lon        : emitter position in degrees
 *  - radius          : globe radius (default 100)
 *  - color           : any THREE.Color-compatible value (hex string works)
 *  - pulseTrigger    : value that changes when an event triggers (e.g. event.id)
 */
export default function SourceEmitter({ lat, lon, radius = 100, color = "#ffffff", pulseTrigger }) {
  const groupRef = useRef();
  const tipRef = useRef();
  const auraRef = useRef();
  const ringRef = useRef();

  // compute the world position once (no allocations per-frame)
  const pos = useMemo(() => latLonToVec3(lat, lon, radius + 0.6), [lat, lon, radius]);

  // pulse animation when pulseTrigger changes
  useEffect(() => {
    if (!tipRef.current) return;

    // small tip pulse
    gsap.fromTo(
      tipRef.current.scale,
      { x: 0.6, y: 0.6, z: 0.6 },
      { x: 1.12, y: 1.12, z: 1.12, duration: 0.28, yoyo: true, repeat: 1, ease: "power2.out" }
    );

    // ring flash: only visible during pulse so we don't show unwanted bubbles
    if (ringRef.current) {
      ringRef.current.visible = true;
      ringRef.current.scale.setScalar(1.0);
      if (ringRef.current.material) ringRef.current.material.opacity = 0.6;
      gsap.to(ringRef.current.scale, { x: 3.2, y: 3.2, z: 3.2, duration: 0.9, ease: "power2.out" });
      gsap.to(ringRef.current.material, {
        opacity: 0,
        duration: 0.9,
        ease: "power2.out",
        onComplete: () => (ringRef.current.visible = false),
      });
    }
  }, [pulseTrigger]);

  // subtle aura animation (per-frame)
  useFrame((state) => {
    const t = state.clock.elapsedTime;
    if (auraRef.current) {
      const s = 1.8 + Math.sin(t * 2.0) * 0.18;
      auraRef.current.scale.setScalar(s);
      // keep opacity small and stable
      if (auraRef.current.material) auraRef.current.material.opacity = 0.22 + Math.sin(t * 1.7) * 0.04;
    }
  });

  return (
    <group position={pos} ref={groupRef} dispose={null}>
      {/* small vertical emitter tip */}
      <mesh ref={tipRef} rotation={[0, 0, 0]}> 
        <cylinderGeometry args={[0.24, 0.34, 1.05, 12]} />
        <meshStandardMaterial
          emissive={new THREE.Color(color)}
          color={new THREE.Color(color)}
          metalness={0.4}
          roughness={0.25}
        />
      </mesh>

      {/* soft aura below the tip */}
      <mesh ref={auraRef} position={[0, -0.12, 0]}> 
        <sphereGeometry args={[1.08, 16, 16]} />
        <meshBasicMaterial color={new THREE.Color(color)} transparent opacity={0.22} depthWrite={false} />
      </mesh>

      {/* expanding ring pulse: visible only during pulse animation */}
      <mesh ref={ringRef} rotation={[Math.PI / 2, 0, 0]} visible={false}>
        <ringGeometry args={[0.9, 1.4, 48]} />
        <meshBasicMaterial color={new THREE.Color(color)} transparent opacity={0.0} side={THREE.DoubleSide} depthWrite={false} depthTest={false} />
      </mesh>
    </group>
  );
}
