/**
 * MedSpatial AI — NPY Loader Utility
 * parses .npy files saved by the backend into typed arrays for Three.js.
 * handles the NPY header format (simplistic version).
 */

export async function loadNpy(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Failed to fetch NPY: ${response.statusText}`);
  const arrayBuffer = await response.arrayBuffer();
  
  // NPY header is usually: [magic8][header_len2][header_text][data]
  // Magic: \x93NUMPY
  const magic = new Uint8Array(arrayBuffer, 0, 6);
  const isNpy = Array.from(magic).map(c => String.fromCharCode(c)).join('') === '\x93NUMPY';
  
  if (!isNpy) {
    // If not valid NPY, try treating as raw float32/uint8 data
    return { data: new Float32Array(arrayBuffer), header: { shape: [128, 128, 128], descr: '<f4' } };
  }

  const headerLen = new Uint16Array(arrayBuffer, 8, 1)[0];
  const headerText = new TextDecoder().decode(new Uint8Array(arrayBuffer, 10, headerLen));
  
  // Extract shape from header text (e.g. 'shape': (128, 128, 128))
  const shapeMatch = headerText.match(/'shape':\s*\(([^)]+)\)/);
  const shape = shapeMatch[1].split(',').map(s => parseInt(s.trim()));
  
  const dtypeMatch = headerText.match(/'descr':\s*'([^']+)'/);
  const dtype = dtypeMatch[1];

  const dataOffset = 10 + headerLen;
  let data;
  
  if (dtype.includes('f4')) {
    data = new Float32Array(arrayBuffer.slice(dataOffset));
  } else if (dtype.includes('u1')) {
    data = new Uint8Array(arrayBuffer.slice(dataOffset));
  } else if (dtype.includes('i8') || dtype.includes('u8')) {
    data = new Uint8Array(arrayBuffer.slice(dataOffset)); // labels are usually uint8
  } else {
    data = new Float32Array(arrayBuffer.slice(dataOffset));
  }

  return { data, shape, dtype };
}
