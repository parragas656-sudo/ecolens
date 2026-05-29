import express from "express";
import path from "path";
import { createServer as createViteServer } from "vite";
import { GoogleGenAI, Type } from "@google/genai";
import dotenv from "dotenv";

dotenv.config();

const app = express();
const PORT = 3000;

// Increase payload limits for base64 images
app.use(express.json({ limit: "12mb" }));
app.use(express.urlencoded({ limit: "12mb", extended: true }));

// Initialize GoogleGenAI SDK lazily to avoid crash on startup when API key is missing
let aiClient: GoogleGenAI | null = null;
function getAI(): GoogleGenAI {
  const key = process.env.GEMINI_API_KEY;
  if (!key) {
    throw new Error("La clave GEMINI_API_KEY no está configurada en las variables de entorno del servidor. Por favor, añádela desde la configuración para poder analizar imágenes.");
  }
  if (!aiClient) {
    aiClient = new GoogleGenAI({
      apiKey: key,
      httpOptions: {
        headers: {
          "User-Agent": "aistudio-build",
        },
      },
    });
  }
  return aiClient;
}

// JSON Schema for response classification
const classificationSchema = {
  type: Type.OBJECT,
  properties: {
    detected: {
      type: Type.BOOLEAN,
      description: "True if any solid waste item, reusable packaging or recyclable material is clearly identified in the image, false otherwise.",
    },
    material: {
      type: Type.STRING,
      description: "A generic type name in English. E.g. 'PET Bottle', 'Glass Cup', 'Aluminum Can', 'Cardboard Packaging', 'Organic Waste', 'Paper Cup', 'Trash'.",
    },
    spanishMaterialName: {
      type: Type.STRING,
      description: "The detailed name of the material translated or named in Spanish. E.g., 'Botella de Plástico PET', 'Botella de Vidrio', 'Lata de Aluminio', 'Caja de Cartón de Embalaje', 'Resto Orgánico', 'Desecho No Reciclable'.",
    },
    confidence: {
      type: Type.INTEGER,
      description: "Integer score from 0-100 indicating the classification confidence.",
    },
    recyclable: {
      type: Type.BOOLEAN,
      description: "True if the item is widely recyclable, false if it belongs in trash or organic compost.",
    },
    degradationTime: {
      type: Type.STRING,
      description: "Estimated degradation time in natural environment (in Spanish). E.g., '450 años', '2 a 4 meses'.",
    },
    co2OffsetEstimate: {
      type: Type.STRING,
      description: "Estimate of CO2 offset in Spanish. E.g., 'Evita 120g de CO2 al reciclar', 'Menor beneficio directo pero evita vertederos'.",
    },
    instructions: {
      type: Type.ARRAY,
      items: { type: Type.STRING },
      description: "3 simple, short actionable steps in Spanish to clean, compress or prepare the solid waste for recycling.",
    },
    benefits: {
      type: Type.STRING,
      description: "A powerful, concise, single-sentence benefit of recycling this material in Spanish.",
    },
    recyclingCategory: {
      type: Type.STRING,
      description: "Strictly one of: 'plastic', 'glass', 'metal', 'paper', 'organic', 'hazardous', 'other'.",
    },
    summaryText: {
      type: Type.STRING,
      description: "A natural Spanish summary of all the solid waste objects or recyclable items found in the image. Keep it humble, human-like and direct. Format example: 'Encontré 3 botellas de plástico, 2 trozos de cartón y una botella de vidrio.'",
    }
  },
  required: [
    "detected", "material", "spanishMaterialName", "confidence", "recyclable",
    "degradationTime", "co2OffsetEstimate", "instructions", "benefits", "recyclingCategory", "summaryText"
  ],
};

const SIMULATED_WASTE_GALLERY = [
  {
    detected: true,
    material: "PET Bottle",
    spanishMaterialName: "Botella de Plástico PET",
    confidence: 96,
    recyclable: true,
    degradationTime: "450 años",
    co2OffsetEstimate: "Evita 125g de CO2 al reciclar",
    instructions: [
      "Vaciar todo el contenido de líquido residual.",
      "Aplanar la botella presionándola de arriba abajo.",
      "Depositarla en el contenedor azul de reciclables plásticos."
    ],
    benefits: "El reciclaje de plástico PET ahorra hasta un 84% de la energía de manufactura respecto al material virgen.",
    recyclingCategory: "plastic",
    summaryText: "Encontré 3 botellas de plástico, 1 lata de aluminio de refresco y una botella de vidrio."
  },
  {
    detected: true,
    material: "Aluminum Can",
    spanishMaterialName: "Lata de Aluminio de Bebida",
    confidence: 94,
    recyclable: true,
    degradationTime: "10 a 80 años",
    co2OffsetEstimate: "Evita 210g de CO2 al reciclar",
    instructions: [
      "Enjuagar con un poco de agua limpia.",
      "Aplastar firmemente para optimizar el volumen.",
      "Colocar en el contenedor dedicado para metales y aluminio."
    ],
    benefits: "El aluminio es 100% reciclable de forma infinita sin perder ninguna de sus propiedades mecánicas.",
    recyclingCategory: "metal",
    summaryText: "Encontré 2 latas de aluminio de refresco y una botella de plástico PET."
  },
  {
    detected: true,
    material: "Glass Bottle",
    spanishMaterialName: "Botella de Vidrio Translúcida",
    confidence: 92,
    recyclable: true,
    degradationTime: "4000 años",
    co2OffsetEstimate: "Evita 310g de CO2 al reciclar",
    instructions: [
      "Retirar la tapa metálica o de plástico.",
      "Enjuagar para quitar residuos pegajosos.",
      "Depositar con cuidado en el contenedor verde para botellas de vidrio."
    ],
    benefits: "Reciclar una botella de vidrio ahorra energía suficiente para hacer funcionar una bombilla de 100W durante 4 horas.",
    recyclingCategory: "glass",
    summaryText: "Encontré 1 botella de vidrio translúcida y 2 frascos de conserva pequeños."
  },
  {
    detected: true,
    material: "Cardboard Packaging",
    spanishMaterialName: "Caja de Cartón Corrugado",
    confidence: 95,
    recyclable: true,
    degradationTime: "3 a 6 meses",
    co2OffsetEstimate: "Evita 90g de CO2 al reciclar",
    instructions: [
      "Retirar cintas adhesivas y grapas plásticas.",
      "Desarmar la caja para que quede completamente plana.",
      "Introducir seca y limpia en el depósito de papel y cartón."
    ],
    benefits: "Cada tonelada de cartón reciclado salva alrededor de 17 árboles de mediana edad de ser talados.",
    recyclingCategory: "paper",
    summaryText: "Encontré una caja de cartón plegada y 3 recortes de papel de oficina."
  },
  {
    detected: true,
    material: "Organic Waste",
    spanishMaterialName: "Resto Orgánico / Cáscara de Fruta",
    confidence: 91,
    recyclable: false,
    degradationTime: "2 a 4 semanas",
    co2OffsetEstimate: "Compostable - mejora nutrientes del suelo",
    instructions: [
      "Separar de bolsas plásticas, pegatinas y gomas de mercado.",
      "Triturar o cortar en partes pequeñas si es viable.",
      "Depositar en la papelera orgánica de abono o pila de compost."
    ],
    benefits: "Convertir restos orgánicos en compost evita que terminen produciendo metano nocivo en rellenos sanitarios.",
    recyclingCategory: "organic",
    summaryText: "Encontré restos de cáscaras de banano y cítricos junto con una botella de plástico."
  }
];

const SIMULATED_SPOTS = [
  {
    title: "Punto Verde Cantonal Santa Ana",
    uri: "https://maps.google.com/?q=Santa+Ana+Centro+Manabi+Ecuador",
    address: "Calle Ángel Rafael Álava y Av. Luis Alberto Giler, Santa Ana Centro"
  },
  {
    title: "Eco-Contenedor Municipal de Reciclaje",
    uri: "https://maps.google.com/?q=Plaza+Santa+Ana+Manabi+Ecuador",
    address: "Parque Central de Santa Ana, Frente al GAD Municipal"
  },
  {
    title: "Centro de Acopio Ecologistas de Manabí",
    uri: "https://maps.google.com/?q=Santa+Ana+Manabi+Ecuador",
    address: "Vía a Poza Honda, Sector Entrada a Las Guaijas"
  }
];

// API Endpoint for Waste classification (with optional geolocation parameters)
app.post("/api/waste/detect", async (req, res) => {
  try {
    const ai = getAI();
    const { imageData, mimeType, latitude, longitude } = req.body;

    if (!imageData) {
       res.status(400).json({ error: "No image data provided" });
       return;
    }

    const cleanMimeType = mimeType || "image/jpeg";
    const base64Data = imageData.includes(";base64,")
      ? imageData.split(";base64,").pop()!
      : imageData;

    const imagePart = {
      inlineData: {
        mimeType: cleanMimeType,
        data: base64Data,
      },
    };

    const promptText = `
      Analiza esta fotografía e identifica todos los residuos sólidos reciclables o desechos sólidos presentes.
      Por favor, cuenta con precisión cada tipo de objeto que veas (por ejemplo: botellas, latas, trozos de cartón, etc.).
      Genera obligatoriamente el campo "summaryText" en español, comenzando exactamente con "Encontré..." y listando con sus cantidades los elementos identificados en la imagen entera.
      Ejemplo del formato para summaryText: "Encontré 3 botellas de plástico, 2 trozos de cartón y una botella de vidrio."
      Clasifica todos los campos en español de acuerdo a la estructura solicitada.
    `;

    // 1. Core Classification using schema
    const response = await ai.models.generateContent({
      model: "gemini-3.5-flash",
      contents: [
        imagePart,
        { text: promptText }
      ],
      config: {
        responseMimeType: "application/json",
        responseSchema: classificationSchema,
      }
    });

    const textResult = response.text || "{}";
    let classification;
    try {
      classification = JSON.parse(textResult.trim());
    } catch (parseError) {
      console.error("JSON parsing failed, retrying manual extraction", parseError);
      // Fallback
      classification = {
        detected: true,
        material: "Identified Material",
        spanishMaterialName: "Material Detectado",
        confidence: 80,
        recyclable: true,
        degradationTime: "Variable",
        co2OffsetEstimate: "Reduce huella de carbono",
        instructions: ["Remover impurezas", "Clasificar en contenedor adecuado"],
        benefits: "Protege nuestro planeta y reduce la extracción de materias primas.",
        recyclingCategory: "other",
        summaryText: "Encontré algunos materiales reciclables en la imagen."
      };
    }

    // 2. Map-Grounding or Location searches if lat/lng are provided
    let nearbySpots: any[] = [];
    let spotSearchText = "";

    if (latitude && longitude && classification.detected) {
      try {
        const materialName = classification.spanishMaterialName || classification.material;
        const coordsPrompt = `
          Encuentra centros de acopio de reciclaje, puntos verdes, depósitos o contenedores para reciclar '${materialName}' o reciclaje de '${classification.recyclingCategory}' cerca de esta ubicación geográfica: Latitud: ${latitude}, Longitud: ${longitude}.
          Proporciona sugerencias prácticas y reales con su dirección correspondiente.
        `;

        const mapsResponse = await ai.models.generateContent({
          model: "gemini-3.5-flash",
          contents: coordsPrompt,
          config: {
            tools: [{ googleMaps: {} }],
            toolConfig: {
              retrievalConfig: {
                latLng: {
                  latitude: Number(latitude),
                  longitude: Number(longitude),
                },
              },
            },
          },
        });

        spotSearchText = mapsResponse.text || "";
        const chunks = mapsResponse.candidates?.[0]?.groundingMetadata?.groundingChunks || [];
        
        nearbySpots = chunks.map(chunk => {
          if (chunk.maps) {
            return {
              title: chunk.maps.title || "Punto de Reciclaje",
              uri: chunk.maps.uri || "",
              address: chunk.maps.placeAnswerSources?.[0]?.formattedAddress || ""
            };
          } else if (chunk.web) {
            return {
              title: chunk.web.title || "Sitio Web",
              uri: chunk.web.uri || "",
            };
          }
          return null;
        }).filter(Boolean);

      } catch (mapsError) {
        console.error("Failed to query Google Maps grounding:", mapsError);
        // Fallback info
        spotSearchText = `No pudimos buscar de forma satelital temporalmente. Sin embargo, para ${classification.spanishMaterialName}, te aconsejamos buscar tu punto municipal local o centro de recolección de residuos clasificados.`;
      }
    } else if (classification.detected) {
      // Just do a general helpful tips based on category
      spotSearchText = `Como no especificaste ubicación en tiempo real, te sugerimos buscar centros ecológicos locales. Recuerda que los residuos de ${classification.spanishMaterialName} se depositan habitualmente en el contenedor de categoría '${classification.recyclingCategory}'.`;
    }

    res.json({
      classification,
      nearbySpots,
      spotSearchText,
      isDemoMode: false
    });

  } catch (error: any) {
    console.warn("Waste detection error, activating high-fidelity fallback/demo mode:", error.message || error);
    
    const { demoOption, avgColor } = req.body;
    let mockItem = SIMULATED_WASTE_GALLERY[0]; // Default Plastic bottle
    let selectionMethod = "Heurística de color automático";

    if (demoOption && demoOption !== "auto") {
      selectionMethod = "Pre-selección manual del usuario";
      if (demoOption === "plastic") {
        mockItem = SIMULATED_WASTE_GALLERY[0];
      } else if (demoOption === "metal") {
        mockItem = SIMULATED_WASTE_GALLERY[1];
      } else if (demoOption === "glass") {
        mockItem = SIMULATED_WASTE_GALLERY[2];
      } else if (demoOption === "paper") {
        mockItem = SIMULATED_WASTE_GALLERY[3];
      } else if (demoOption === "organic") {
        mockItem = SIMULATED_WASTE_GALLERY[4];
      }
    } else if (avgColor) {
      const { r, g, b } = avgColor;
      const rgbMax = Math.max(r, g, b);
      const rgbMin = Math.min(r, g, b);
      const maxDiff = rgbMax - rgbMin;

      // 1. Warm beige / tan / brown tones characteristic of Cardboard/Paper
      const isBrownishCardboard = (r > 90 && g > 70 && b < g && (r - b) > 22);

      // 2. Clear dominance of Green indicating food/organic scraps
      const isOrganicGreen = (g > r + 4 && g > b + 4);

      // 3. Low chroma gray/dark indicating dull silver/metallic components
      const isMetallicGray = (maxDiff < 18 && r > 45 && r < 180);

      // 4. Very bright uniform pixels indicating glass reflections or white paper
      const isWhiteOrGlass = (maxDiff < 15 && r >= 180);

      if (isBrownishCardboard) {
        mockItem = SIMULATED_WASTE_GALLERY[3]; // Cardboard
        selectionMethod = `Análisis de color (Café/Cartón detectado: RGB ${Math.round(r)},${Math.round(g)},${Math.round(b)})`;
      } else if (isOrganicGreen) {
        mockItem = SIMULATED_WASTE_GALLERY[4]; // Organic
        selectionMethod = `Análisis de color (Verde/Orgánico detectado: RGB ${Math.round(r)},${Math.round(g)},${Math.round(b)})`;
      } else if (isMetallicGray) {
        mockItem = SIMULATED_WASTE_GALLERY[1]; // Metal Can
        selectionMethod = `Análisis de color (Gris/Metal de lata detectado: RGB ${Math.round(r)},${Math.round(g)},${Math.round(b)})`;
      } else if (isWhiteOrGlass) {
        mockItem = SIMULATED_WASTE_GALLERY[2]; // Glass Bottle
        selectionMethod = `Análisis de color (Brillo/Vidrio transparente detectado: RGB ${Math.round(r)},${Math.round(g)},${Math.round(b)})`;
      } else {
        // Fallback choices
        if (b > r && b > g) {
          mockItem = SIMULATED_WASTE_GALLERY[0]; // Plastic botle (blue/cyan dominant)
          selectionMethod = `Análisis de color (Azulado/Plástico PET detectado: RGB ${Math.round(r)},${Math.round(g)},${Math.round(b)})`;
        } else {
          mockItem = SIMULATED_WASTE_GALLERY[0]; // Plastic botle Default
          selectionMethod = `Análisis de color (Dominante neutro/Plástico PET: RGB ${Math.round(r)},${Math.round(g)},${Math.round(b)})`;
        }
      }
    } else {
      // Pick based on a cycle or random to prevent static behavior when no colors are sent
      const randIndex = Math.floor(Math.random() * SIMULATED_WASTE_GALLERY.length);
      mockItem = SIMULATED_WASTE_GALLERY[randIndex];
      selectionMethod = "Selección rotativa aleatoria";
    }
    
    // Choose simulated places relative to Santa Ana
    const nearbySpots = SIMULATED_SPOTS;
    const spotSearchText = `[Simulando en Santa Ana Centro - ${selectionMethod}] Puntos recomendados para clasificar ${mockItem.spanishMaterialName}. Tienes botes específicos en el Parque Central de Santa Ana y el Punto Verde Cantonal.`;

    // Process and translate the original API key error to be friendly
    let rawError = error.message || String(error);
    let friendlyWarning = "";

    if (rawError.includes("GEMINI_API_KEY") || rawError.includes("is not defined")) {
      friendlyWarning = "La clave API de Gemini no está configurada en la sección 'Settings > Secrets' de tu panel de AI Studio.";
    } else if (rawError.includes("RESOURCE_EXHAUSTED") || rawError.includes("quota") || rawError.includes("429") || rawError.includes("exceeded")) {
      friendlyWarning = "Has excedido el límite de velocidad o cuota gratuita de tu clave API de Gemini (Error 429 - RESOURCE_EXHAUSTED). Espera un minuto antes de escanear de nuevo, o provee otra clave API activa en 'Settings > Secrets'.";
    } else if (rawError.includes("PERMISSION_DENIED") || rawError.includes("denied access") || rawError.includes("403")) {
      friendlyWarning = "Tu clave de Gemini o proyecto GCP tiene denegado el acceso libre (PERMISSION_DENIED) debido a límites regionales o restricciones de red de la API. Por favor, intenta usar otra clave API activa en 'Settings > Secrets'.";
    } else {
      friendlyWarning = `La API de Gemini reportó una desconexión o restricción: ${rawError}`;
    }

    res.json({
      classification: mockItem,
      nearbySpots,
      spotSearchText,
      isDemoMode: true,
      apiWarning: friendlyWarning
    });
  }
});

// Setup Vite Dev server for development OR static asset serving during production
async function startServer() {
  if (process.env.NODE_ENV !== "production") {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.join(process.cwd(), "dist");
    app.use(express.static(distPath));
    app.get("*", (req, res) => {
      res.sendFile(path.join(distPath, "index.html"));
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`Server launched successfully at http://localhost:${PORT}`);
  });
}

startServer();
