/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,jsx,ts,tsx}"],
  theme: {
    extend: {
      fontFamily: {
        display: ["\"Space Grotesk\"", "system-ui", "sans-serif"],
        body: ["\"Space Grotesk\"", "system-ui", "sans-serif"],
        accent: ["\"Fraunces\"", "serif"],
      },
      boxShadow: {
        glow: "0 0 35px rgba(20, 184, 166, 0.35)",
      },
    },
  },
  plugins: [],
}
