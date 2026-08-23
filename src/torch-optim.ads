with Ada.Finalization; use Ada.Finalization;

with Interfaces.C;

package Torch.Optim is
   
   -- -------------------------------------------------------------------------
   
   type SGD_Options_Type is new Ada.Finalization.Limited_Controlled with 
     private;
   
   overriding
   procedure Finalize (SGD : in out SGD_Options_Type);
   
   function Make_SGD_Options (Learning_Rate : Long_Float)
                             return SGD_Options_Type;
   
   function Make_SGD_Options (Learning_Rate : Long_Float;
                              Momentum : Long_Float)
                             return SGD_Options_Type;
   
   procedure Set_Momentum (SGD : in out SGD_Options_Type;
                           Momentum : Long_Float);
   
   -- -------------------------------------------------------------------------
   
   type SGD_Type is tagged limited private;
   
   function Make_SGD_Optimiser (Parameters : Vector_Of_Tensor_Type;
                                Options : SGD_Options_Type'Class)
                               return SGD_Type;
   
   procedure Zero_Grad (SGD : in out Sgd_Type);
   
   procedure Step (SGD : in out Sgd_Type);

   --  Adam adapts the learning rate for each parameter.  Beta_1 and Beta_2
   --  control its moving averages and normally keep their defaults.
   type Adam_Type is tagged limited private;

   function Make_Adam_Optimiser
     (Parameters    : Vector_Of_Tensor_Type;
      Learning_Rate : Long_Float := 0.001;
      Beta_1        : Long_Float := 0.9;
      Beta_2        : Long_Float := 0.999;
      Weight_Decay  : Long_Float := 0.0) return Adam_Type;

   procedure Zero_Grad (Adam : in out Adam_Type);
   procedure Step (Adam : in out Adam_Type);
   
private
   
   -- -------------------------------------------------------------------------
   -- Shadow_SGD_Options_Type
   
    -- created and managed on the C++ side:
   type Shadow_SGD_Options_Type is null record;
   
   type Shadow_SGD_Options_Access is access Shadow_SGD_Options_Type;
   
   type SGD_Options_Type is new Ada.Finalization.Limited_Controlled with
      record
         Shadow_SGD_Options : Shadow_SGD_Options_Access;
      end record;
   
   subtype Double is Interfaces.C.double;
   
   function New_Shadow_SGD_Options (Learning_Rate : Double)
                                   return Shadow_SGD_Options_Access
   with
     Import => True, 
     Convention => CPP, 
     External_Name => "new_sgd_options";
   
   procedure Delete_Shadow_SGD_Options (O : Shadow_SGD_Options_Access)
   with
     Import => True, 
     Convention => CPP,
     External_Name => "delete_sgd_options";
   
   procedure Set_Momentum (O : Shadow_SGD_Options_Access; Momentum : Double)
   with
     Import => True, 
     Convention => CPP,
     External_Name => "set_momentum";
   
   -- -------------------------------------------------------------------------
   -- SGD_Type
   
   -- created and managed on the C++ side:
   type Shadow_SGD_Type is null record;

   type Shadow_SGD_Access is access Shadow_SGD_Type;
   
   type SGD_Type is new Ada.Finalization.Limited_Controlled with
      record
         Shadow_SGD : Shadow_SGD_Access;
      end record;
   
   overriding
   procedure Finalize (SGD : in out SGD_Type);
   
   function New_Shadow_SGD (Parameters : Shadow_Vector_Of_Tensor_Access;
                            Options : Shadow_SGD_Options_Access)
                           return Shadow_SGD_Access
   with
     Import => True,
     Convention => CPP,
     External_Name => "new_sgd";
   
   procedure Delete_Shadow_SGD (S : Shadow_SGD_Access)
   with
     Import => True,
     Convention => CPP,
     External_Name => "delete_sgd";
   
   procedure SGD_Zero_Grad (S : Shadow_SGD_Access)
   with
     Import => True,
     Convention => CPP,
     External_Name => "sgd_zero_grad";
   
   procedure SGD_Step (S : Shadow_SGD_Access)
   with
     Import => True,
     Convention => CPP,
     External_Name => "sgd_step";

   -- -------------------------------------------------------------------------

   type Shadow_Adam_Type is null record;
   type Shadow_Adam_Access is access Shadow_Adam_Type;

   type Adam_Type is new Ada.Finalization.Limited_Controlled with record
      Shadow_Adam : Shadow_Adam_Access;
   end record;

   overriding procedure Finalize (Adam : in out Adam_Type);

   function New_Shadow_Adam
     (Parameters : Shadow_Vector_Of_Tensor_Access;
      Learning_Rate, Beta_1, Beta_2, Weight_Decay : Double)
      return Shadow_Adam_Access
   with Import => True, Convention => CPP, External_Name => "new_adam";

   procedure Delete_Shadow_Adam (Adam : Shadow_Adam_Access)
   with Import => True, Convention => CPP, External_Name => "delete_adam";

   procedure Adam_Zero_Grad (Adam : Shadow_Adam_Access)
   with Import => True, Convention => CPP, External_Name => "adam_zero_grad";

   procedure Adam_Step (Adam : Shadow_Adam_Access)
   with Import => True, Convention => CPP, External_Name => "adam_step";
   
end;
