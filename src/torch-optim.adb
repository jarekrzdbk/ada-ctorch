with GNAT.Source_Info; use GNAT.Source_Info;

package body Torch.Optim is

   overriding procedure Finalize (Adam : in out Adam_Type) is
   begin
      if Adam.Shadow_Adam /= null then
         Delete_Shadow_Adam (Adam.Shadow_Adam);
      end if;
   end Finalize;

   function Make_Adam_Optimiser
     (Parameters    : Vector_Of_Tensor_Type;
      Learning_Rate : Long_Float := 0.001;
      Beta_1        : Long_Float := 0.9;
      Beta_2        : Long_Float := 0.999;
      Weight_Decay  : Long_Float := 0.0) return Adam_Type
   is
   begin
      return Result : Adam_Type :=
        (Ada.Finalization.Limited_Controlled with
         Shadow_Adam => New_Shadow_Adam
           (Parameters.Shadow_Vector,
            Double (Learning_Rate), Double (Beta_1), Double (Beta_2),
            Double (Weight_Decay)))
      do
         if Result.Shadow_Adam = null then
            raise Storage_Error with "could not allocate Adam optimiser";
         end if;
      end return;
   end Make_Adam_Optimiser;

   procedure Zero_Grad (Adam : in out Adam_Type) is
   begin
      Adam_Zero_Grad (Adam.Shadow_Adam);
   end Zero_Grad;

   procedure Step (Adam : in out Adam_Type) is
   begin
      Adam_Step (Adam.Shadow_Adam);
   end Step;
   
   overriding
   procedure Finalize (SGD : in out SGD_Type) is
   begin
      if SGD.Shadow_SGD /= null then
         Delete_Shadow_SGD (SGD.Shadow_SGD);
      end if;
   end;
   
   function Make_SGD_Optimiser (Parameters : Vector_Of_Tensor_Type;
                                Options : SGD_Options_Type'Class)
                               return SGD_Type is
   begin
      return Ret : SGD_Type :=
        (
         Ada.Finalization.Limited_Controlled with
         Shadow_SGD => New_Shadow_SGD
           (
            Parameters => Parameters.Shadow_Vector,
            Options    => Options.Shadow_SGD_Options
           )
        )
      do
         if Ret.Shadow_SGD = null then
            raise Storage_Error with
              "Cold not allocate new shadow SGD optimiser on the C++ side " &
              "in """ & Enclosing_Entity & """";
         end if;
      end return;
   end;
   
   procedure Zero_Grad (SGD : in out SGD_Type) is
   begin
      SGD_Zero_Grad (SGD.Shadow_SGD);
   end;
     
   procedure Step (SGD : in out SGD_Type) is
   begin
      SGD_Step (SGD.Shadow_SGD);
   end;

   -- -------------------------------------------------------------------------
   
   overriding
   procedure Finalize (SGD : in out SGD_Options_Type) is
   begin
      if SGD.Shadow_SGD_Options /= null then
         Delete_Shadow_SGD_Options (SGD.Shadow_SGD_Options);
      end if;
   end;
   
   function Make_SGD_Options (Learning_Rate : Long_Float)
                             return SGD_Options_Type is
   begin
      return Ret : SGD_Options_Type :=
        (
         Ada.Finalization.Limited_Controlled with
         Shadow_SGD_Options => New_Shadow_SGD_Options (Double (Learning_Rate))
        )
      do 
         if Ret.Shadow_SGD_Options = null then
            raise Storage_Error with "Could not create new " &
              "torch::optim::SGDOptions " &
              "on the C++ side in """ & Enclosing_Entity & """";
         end if;
      end return;
   end;
   
   procedure Set_Momentum (SGD : in out SGD_Options_Type; Momentum : Long_Float) is
   begin
      if SGD.Shadow_SGD_Options /= null then
         Set_Momentum (SGD.Shadow_SGD_Options, Double (Momentum));
      else
         raise Program_Error with
           "Shadow object is null (not created?) when calling """ &
           Enclosing_Entity & """";
      end if;
   end;
   
   function Make_SGD_Options (Learning_Rate : Long_Float;
                              Momentum : Long_Float)
                             return SGD_Options_Type is
   begin
      return Ret : SGD_Options_Type := Make_SGD_Options (Learning_Rate)
      do
         Set_Momentum (Ret, Momentum);
      end return;
   end;
   
end;
