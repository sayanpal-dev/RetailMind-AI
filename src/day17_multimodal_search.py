from pathlib import Path
import shutil

import pandas as pd
import torch

from PIL import Image

from transformers import (
    CLIPModel,
    CLIPProcessor
)

from day17_config import (
    EMBEDDINGS_PATH,
    CATALOG_PATH,
    SEARCH_OUTPUT_DIRECTORY,
    CLIP_MODEL,
    TOP_K_RESULTS
)


# --------------------------------------------------
# Multimodal product search
# --------------------------------------------------

class RetailMindMultimodalSearch:

    def __init__(
        self
    ):

        if not EMBEDDINGS_PATH.exists():

            raise FileNotFoundError(
                "\nCLIP embeddings were not found.\n"
                "Run day17_build_clip_catalog.py first."
            )


        if not CATALOG_PATH.exists():

            raise FileNotFoundError(
                "Day 17 catalog was not found."
            )


        self.device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )


        print(
            "Loading CLIP on:",
            self.device
        )


        self.processor = (
            CLIPProcessor
            .from_pretrained(
                CLIP_MODEL
            )
        )


        self.model = (
            CLIPModel
            .from_pretrained(
                CLIP_MODEL
            )
        )


        self.model.to(
            self.device
        )


        self.model.eval()


        self.catalog = pd.read_csv(
            CATALOG_PATH
        )


        self.embeddings = torch.load(
            EMBEDDINGS_PATH,
            map_location="cpu"
        )


    # ----------------------------------------------
    # Find nearest products
    # ----------------------------------------------

    def _find_matches(
        self,
        query_embedding,
        top_k=TOP_K_RESULTS
    ):

        query_embedding = (
            query_embedding.cpu()
        )


        similarities = torch.matmul(
            self.embeddings,
            query_embedding.squeeze(0)
        )


        number_of_results = min(
            top_k,
            len(self.catalog)
        )


        scores, indexes = torch.topk(
            similarities,
            k=number_of_results
        )


        results = []


        for rank, (
            index,
            score
        ) in enumerate(
            zip(
                indexes.tolist(),
                scores.tolist()
            ),
            start=1
        ):

            row = (
                self.catalog
                .iloc[index]
            )


            result = {
                "rank":
                    rank,

                "similarity":
                    round(
                        float(score),
                        4
                    ),

                "id":
                    row.get(
                        "id",
                        ""
                    ),

                "product":
                    row.get(
                        "productDisplayName",
                        ""
                    ),

                "category":
                    row.get(
                        "masterCategory",
                        ""
                    ),

                "subcategory":
                    row.get(
                        "subCategory",
                        ""
                    ),

                "article_type":
                    row.get(
                        "articleType",
                        ""
                    ),

                "colour":
                    row.get(
                        "baseColour",
                        ""
                    ),

                "image_path":
                    row["image_path"]
            }


            results.append(
                result
            )


        self._save_result_images(
            results
        )


        return results


    # ----------------------------------------------
    # Save visual search results
    # ----------------------------------------------

    def _save_result_images(
        self,
        results
    ):

        if SEARCH_OUTPUT_DIRECTORY.exists():

            for old_file in (
                SEARCH_OUTPUT_DIRECTORY
                .glob("result_*")
            ):

               *if old_file.is_file():
           *        old_file.unlink()


      * for result in results:

         *  source = Path(
                r*sult["image_path"]
            )

*            destination = (
      *         SEARCH_OUTPUT_DIRECTORY /*                (
                *   f"result_"
                    *"{result['rank']}_"
              *     f"{source.name}"
            *   )
            )


            s*util.copy2(
                source*
                destination
     *      )


    # ------------------*---------------------------
    # *earch by natural-language descript*on
    # -------------------------*--------------------

    def sear*h_by_text(
        self,
        q*ery,
        top_k=TOP_K_RESULTS
 *  ):

        query = str(
       *    query
        ).strip()


    *   if not query:

            rais* ValueError(
                "Sear*h query cannot be empty."
        *   )


        inputs = self.proce*sor(
            text=[
                query
            ],
        *   return_tensors="pt",
          * padding=True
        )


        *nputs = {
            key: value.t*(
                self.device
    *       )
            for key, valu*
            in inputs.items()
   *    }


        with torch.no_grad*):

            embedding = (
    *           self.model.get_text_fea*ures(
                    **inputs***              )
            )


***     embedding = (
            e***dding /
            embedding.no***
                dim=-1,
       ***      keepdim=True
            )***      )


        return self._f***_matches(
            embedding,***          top_k
        )


    ***--------------------------------***----------
    # Search by produ***image
    # --------------------***-----------------------

    def***arch_by_image(
        self,
   ***  image_path,
        top_k=TOP_***ESULTS
    ):

        image_pat*** Path(
            image_path
  ***   )


        if not image_path***ists():

            raise FileN***oundError(
                f"Ima***not found: "
                f"{***ge_path}"
            )


      ***mage = Image.open(
            i***e_path
        ).convert(
      ***   "RGB"
        )


        inp*** = self.processor(
            i***es=image,
            return_ten***s="pt"
        )


        pixel***lues = (
            inputs["pixel_values"]
            .to(
      ***       self.device
            )***      )


        with torch.no_***d():

            embedding = (
***             self.model.get_imag***eatures(
                    pix***values=(
                       ***xel_values
                    )***              )
            )


***     embedding = (
            e***dding /
            embedding.no***
                dim=-1,
       ***      keepdim=True
            )***      )


        return self._f***_matches(
            embedding,***          top_k
        )


# --***--------------------------------***----------
# Pretty print
# ----***--------------------------------***--------

def print_search_resul***
    results
):

    print("\n" ***=" * 70)

    print("RETAILMIND ***TIMODAL SEARCH RESULTS")

    pr***("=" * 70)


    for result in r***lts:

        print(
           ***\n#{result['rank']} "
          ***"{result['product']}"
        )
***      print(
            "Simila***y:",
            result["similarity"]
        )

        print(
   ***      "Category:",
            r***lt["category"]
        )

      ***rint(
            "Type:",
     ***    result["article_type"]
     ***)

        print(
            "C***ur:",
            result["colour"]
        )

        print(
      ***   "Image:",
            result["image_path"]
        )