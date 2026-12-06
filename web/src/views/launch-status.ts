import type { Compatibility, RecipeOption } from '../catalog'

export function launchMessage(engine: string, engineCompatibility: Compatibility | undefined, recipeCount: number, recipe: RecipeOption | undefined): { heading: string; body: string } | null {
  if (!engine) return { heading: 'Choose an engine', body: 'Select an engine to review its recipes and compatibility.' }
  if (recipe?.compatibility.status === 'unsupported') return { heading: 'This recipe is not supported', body: recipe.compatibility.reason }
  if (recipe?.compatibility.status === 'unknown') return { heading: 'Recipe compatibility is not verified', body: recipe.compatibility.reason }
  if (recipe) return null
  if (engineCompatibility?.status === 'unsupported') return { heading: 'This engine cannot use this checkpoint', body: engineCompatibility.reason }
  if (engineCompatibility?.status === 'unknown') return { heading: 'Engine compatibility is not verified', body: engineCompatibility.reason }
  if (!recipeCount) return { heading: `No saved recipe for ${engine}`, body: 'Checkpoint metadata matches this runtime. Create a recipe to configure the launch.' }
  return { heading: 'Choose a recipe', body: 'Select a saved recipe to review its settings and readiness.' }
}
