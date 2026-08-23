with Ada.Finalization;

package Torch.NN is
   
   type Module is new Ada.Finalization.Limited_Controlled with private;
   
   overriding
   procedure Initialize (M : in out Module);
   
   overriding
   procedure Finalize (M : in out Module);
   
   function Forward (Self : in out Module; X : Tensor) return Tensor;
   
   function Is_Training (Self : in Module) return Boolean;
   
   function Parameters (M : Module) return Vector_Of_Tensor_Type;
   
   -- Switch the Module M to training mode:
   procedure Train (M : Module);
   
   -- Switch the Module M to evaluation (test) mode:
   procedure Eval (M : Module);
   
   procedure To (M : Module; D : Device_Type'Class);

   -- Save and restore all parameters and buffers belonging to M and its
   -- registered submodules.  The model architecture must be constructed and
   -- registered before Load is called.
   procedure Save (M : Module'Class; File_Name : String);

   procedure Load (M : Module'Class; File_Name : String);
   
   -- ------------------------------------------------------------------------
   
   type Conv1d_Options is new Ada.Finalization.Limited_Controlled with private;
   
   overriding
   procedure Finalize (CO : in out Conv1d_Options);
   
   function Make_Conv1d_Options
     (
      X, Y : Int64_T;
      Kernel_Size : Int64_T
     ) return Conv1d_Options;
   
   -- ------------------------------------------------------------------------
   
   type Conv1d is new Ada.Finalization.Limited_Controlled with private;
   
   overriding
   procedure Initialize (C : in out Conv1d);
   
   overriding
   procedure Finalize (C : in out Conv1d);
   
   function Make_Conv1d (Options : Conv1d_Options'Class) return Conv1d;
   
   function Make_Conv1d (X, Y : Int64_T; Kernel_Size : Int64_T) return Conv1d;

   --  X must have shape [batch, input channels, sequence length].
   function Forward (Self : in out Conv1d; X : Tensor) return Tensor;
   
   -- ------------------------------------------------------------------------
   
   type Conv2d_Options is new Ada.Finalization.Limited_Controlled with private;
   
   overriding
   procedure Finalize (CO : in out Conv2d_Options);
   
   function Make_Conv2d_Options
     (
      X, Y : Int64_T;
      Kernel_Size : Int64_T;
      Stride      : Int64_T := 1;
      Padding     : Int64_T := 0;
      Dilation    : Int64_T := 1;
      Groups      : Int64_T := 1;
      Bias        : Boolean := True
     ) return Conv2d_Options;
   
   -- ------------------------------------------------------------------------
   
   type Conv2d is new Ada.Finalization.Limited_Controlled with private;
   
   overriding
   procedure Initialize (C : in out Conv2d);
   
   overriding
   procedure Finalize (C : in out Conv2d);
   
   function Forward (Self : in out Conv2d; X: Tensor) return Tensor;
   
   function Make_Conv2d (Options : Conv2d_Options'Class) return Conv2d;
   
   function Make_Conv2d (X, Y : Int64_T; Kernel_Size : Int64_T) return Conv2d;
   
   -- ------------------------------------------------------------------------
   
   type Linear is new Ada.Finalization.Limited_Controlled with private;
   
   overriding
   procedure Initialize (C : in out Linear);
   
   overriding
   procedure Finalize (C : in out Linear);
   
   function Forward (Self : in out Linear; X: Tensor) return Tensor;
   
   function Make_Linear (X, Y : Int64_T) return Linear;
   
   -- ------------------------------------------------------------------------
   
   type Dropout2d is new Ada.Finalization.Limited_Controlled with private;
   
   overriding
   procedure Initialize (C : in out Dropout2d);
   
   overriding
   procedure Finalize (C : in out Dropout2d);
   
   function Forward (Self : in out Dropout2d; X: Tensor) return Tensor;

   --  A transposed convolution learns how to enlarge an image.  It is the
   --  core image-growing layer used by generator networks such as DCGAN.
   type Conv_Transpose2d is new Ada.Finalization.Limited_Controlled with private;

   overriding procedure Initialize (Layer : in out Conv_Transpose2d);
   overriding procedure Finalize (Layer : in out Conv_Transpose2d);

   function Make_Conv_Transpose2d
     (X, Y           : Int64_T;
      Kernel_Size    : Int64_T;
      Stride         : Int64_T := 1;
      Padding        : Int64_T := 0;
      Output_Padding : Int64_T := 0;
      Bias           : Boolean := True) return Conv_Transpose2d;

   function Forward
     (Self : in out Conv_Transpose2d; X : Tensor) return Tensor;

   --  Batch normalization keeps each channel's scale well behaved while a
   --  network trains, which is especially useful in deeper networks.
   type Batch_Norm2d is new Ada.Finalization.Limited_Controlled with private;

   overriding procedure Initialize (Layer : in out Batch_Norm2d);
   overriding procedure Finalize (Layer : in out Batch_Norm2d);

   function Make_Batch_Norm2d (Features : Int64_T) return Batch_Norm2d;
   function Forward (Self : in out Batch_Norm2d; X : Tensor) return Tensor;
   
   -- -------------------------------------------------------------------------
   
   -- Functions for registering different (sub)modules:
   
   procedure Register_Module (M : Module'Class;
                              Name : String;
                              Layer : Conv1d'Class);

   procedure Register_Module (M : Module'Class; 
                              Name : String;
                              Layer : Conv2d'Class);
   
   procedure Register_Module (M : Module'Class; 
                              Name : String;
                              Layer : Linear'Class);
   
   procedure Register_Module (M : Module'Class; 
                              Name : String;
                              Layer : Dropout2d'Class);

   procedure Register_Module (M : Module'Class;
                              Name : String;
                              Layer : Conv_Transpose2d'Class);

   procedure Register_Module (M : Module'Class;
                              Name : String;
                              Layer : Batch_Norm2d'Class);
   
private
   
   type Module_Access is access all Module;
   
   type Module_Class_Access is access all Module'Class;
   
   type Shadow_Module_Type is null record; -- Declared in full and managed on the C++ side
   
   type Shadow_Module_Access is access Shadow_Module_Type;
   
   type Module is new Ada.Finalization.Limited_Controlled with record
      Shadow_Module : Shadow_Module_Access; 
   end record;
   
   function New_AdaShadowModule (M : Module_Access) return Shadow_Module_Access
     with Import => True,
     Convention => CPP,
     External_Name => "new_AdaShadowModule";
   
   procedure Delete_AdaShadowModule (SM : Shadow_Module_Access)
     with Import => True,
     Convention => CPP,
     External_Name => "delete_AdaShadowModule";
   
   function Call_Ada_Forward_Method
     (
      M : Module_Class_Access;
      X : Shadow_Tensor_Access;
      Result : Shadow_Tensor_Access
     ) return Shadow_Tensor_Access
     with
     Export => True,
     Convention => CPP,
     External_Name => "call_ada_forward_method";

   function Module_Is_Training (M : Shadow_Module_Access) return UInt8_T
   with
     Import => True, 
     Convention => CPP, 
     External_Name => "module_is_training";
   
   procedure Shadow_Module_To_Device (M : Shadow_Module_Access;
                                      D : Shadow_Torch_Device_Access)
   with
     Import => True, 
     Convention => CPP, 
     External_Name => "shadow_module_to_device";
     
   -- ------------------------------------------------------------------------
   
   type Conv1d_Options_Access is access all Conv1d_Options;
   
   type Conv1d_Options_Class_Access is access all Conv1d_Options'Class;
   
   -- Declared in full and managed on the C++ side:
   type Shadow_Conv1d_Options_Type is null record;
   
   type Shadow_Conv1d_Options_Access is access Shadow_Conv1d_Options_Type;
   
   type Conv1d_Options is new Ada.Finalization.Limited_Controlled with record
      Shadow_Conv1d_Options : Shadow_Conv1d_Options_Access;
   end record;
   
   function New_AdaShadowConv1dOptions (X, Y : Int64_T;
                                        Kernel_Size : Int64_T
                                       ) return Shadow_Conv1d_Options_Access
   with Import => True,
     Convention => CPP,
     External_Name => "new_AdaShadowConv1dOptions";
   
   procedure Delete_AdaShadowConv1dOptions (SC : Shadow_Conv1d_Options_Access)
     with Import => True,
     Convention => CPP,
     External_Name => "delete_AdaShadowConv1dOptions";
   
   -- ------------------------------------------------------------------------
   
   type Conv1d_Access is access all Conv1d;
   
   type Conv1d_Class_Access is access all Conv1d'Class;
   
   type Shadow_Conv1d_Type is null record; -- Declared in full and managed on the C++ side
   
   type Shadow_Conv1d_Access is access Shadow_Conv1d_Type;
   
   type Conv1d is new Ada.Finalization.Limited_Controlled with record
      Shadow_Conv1d : Shadow_Conv1d_Access;
   end record;
   
   function New_AdaShadowConv1d (CA : Conv1d_Access) return Shadow_Conv1d_Access
     with Import => True,
     Convention => CPP,
     External_Name => "new_AdaShadowConv1d";
   
   function New_AdaShadowConv1d_For_Options (CO : Shadow_Conv1d_Options_Access)
                                            return Shadow_Conv1d_Access
     with Import => True,
     Convention => CPP,
     External_Name => "new_AdaShadowConv1d_for_options";
   
   procedure Delete_AdaShadowConv1d (SC : Shadow_Conv1d_Access)
     with Import => True,
     Convention => CPP,
     External_Name => "delete_AdaShadowConv1d";
   
   -- ------------------------------------------------------------------------
   
   type Conv2d_Options_Access is access all Conv2d_Options;
   
   type Conv2d_Options_Class_Access is access all Conv2d_Options'Class;
   
   -- Declared in full and managed on the C++ side:
   type Shadow_Conv2d_Options_Type is null record;
   
   type Shadow_Conv2d_Options_Access is access Shadow_Conv2d_Options_Type;
   
   type Conv2d_Options is new Ada.Finalization.Limited_Controlled with record
      Shadow_Conv2d_Options : Shadow_Conv2d_Options_Access;
   end record;
   
   function New_AdaShadowConv2dOptions (X, Y : Int64_T;
                                        Kernel_Size : Int64_T;
                                        Stride      : Int64_T;
                                        Padding     : Int64_T;
                                        Dilation    : Int64_T;
                                        Groups      : Int64_T;
                                        Bias        : UInt8_T
                                       ) return Shadow_Conv2d_Options_Access
   with Import => True,
     Convention => CPP,
     External_Name => "new_AdaShadowConv2dOptions";
   
   procedure Delete_AdaShadowConv2dOptions (SC : Shadow_Conv2d_Options_Access)
     with Import => True,
     Convention => CPP,
     External_Name => "delete_AdaShadowConv2dOptions";
   
   -- ------------------------------------------------------------------------
   
   type Conv2d_Access is access all Conv2d;
   
   type Conv2d_Class_Access is access all Conv2d'Class;
   
   type Shadow_Conv2d_Type is null record; -- Declared in full and managed on the C++ side
   
   type Shadow_Conv2d_Access is access Shadow_Conv2d_Type;
   
   type Conv2d is new Ada.Finalization.Limited_Controlled with record
      Shadow_Conv2d : Shadow_Conv2d_Access;
   end record;
   
   function New_AdaShadowConv2d (CA : Conv2d_Access) return Shadow_Conv2d_Access
     with Import => True,
     Convention => CPP,
     External_Name => "new_AdaShadowConv2d";
   
   function New_AdaShadowConv2d_For_Options (CO : Shadow_Conv2d_Options_Access)
                                            return Shadow_Conv2d_Access
     with Import => True,
     Convention => CPP,
     External_Name => "new_AdaShadowConv2d_for_options";
   
   procedure Delete_AdaShadowConv2d (SC : Shadow_Conv2d_Access)
     with Import => True,
     Convention => CPP,
     External_Name => "delete_AdaShadowConv2d";
   
   -- ------------------------------------------------------------------------
   
   type Linear_Access is access all Linear;
   
   type Linear_Class_Access is access all Linear'Class;
   
   type Shadow_Linear_Type is null record; -- Declared in full and managed on the C++ side
   
   type Shadow_Linear_Access is access Shadow_Linear_Type;
   
   type Linear is new Ada.Finalization.Limited_Controlled with record
      Shadow_Linear : Shadow_Linear_Access;
   end record;
   
   function New_AdaShadowLinear (CA : Linear_Access) return Shadow_Linear_Access
     with Import => True,
     Convention => CPP,
     External_Name => "new_AdaShadowLinear";
   
   function New_AdaShadowLinear_XY (X, Y : Int64_T)
                                   return Shadow_Linear_Access
     with Import => True,
     Convention => CPP,
     External_Name => "new_AdaShadowLinear_XY";
   
   procedure Delete_AdaShadowLinear (SC : Shadow_Linear_Access)
     with Import => True,
     Convention => CPP,
     External_Name => "delete_AdaShadowLinear";
   
   -- ------------------------------------------------------------------------
   
   type Dropout2d_Access is access all Dropout2d;
   
   type Dropout2d_Class_Access is access all Dropout2d'Class;
   
   type Shadow_Dropout2d_Type is null record; -- Declared in full and managed on the C++ side
   
   type Shadow_Dropout2d_Access is access Shadow_Dropout2d_Type;
   
   type Dropout2d is new Ada.Finalization.Limited_Controlled with record
      Shadow_Dropout2d : Shadow_Dropout2d_Access;
   end record;
   
   function New_AdaShadowDropout2d (CA : Dropout2d_Access) return Shadow_Dropout2d_Access
     with Import => True,
     Convention => CPP,
     External_Name => "new_AdaShadowDropout2d";
   
   procedure Delete_AdaShadowDropout2d (SC : Shadow_Dropout2d_Access)
     with Import => True,
     Convention => CPP,
     External_Name => "delete_AdaShadowDropout2d";

   -- ------------------------------------------------------------------------

   type Shadow_Conv_Transpose2d_Type is null record;
   type Shadow_Conv_Transpose2d_Access is access Shadow_Conv_Transpose2d_Type;

   type Conv_Transpose2d is new Ada.Finalization.Limited_Controlled with record
      Shadow_Layer : Shadow_Conv_Transpose2d_Access;
   end record;

   function New_Empty_Conv_Transpose2d return Shadow_Conv_Transpose2d_Access
   with Import => True, Convention => CPP,
     External_Name => "new_ada_shadow_conv_transpose2d_empty";

   function New_Conv_Transpose2d
     (X, Y, Kernel_Size, Stride, Padding, Output_Padding : Int64_T;
      Bias : UInt8_T;
      E : Ada_C_Error_Access) return Shadow_Conv_Transpose2d_Access
   with Import => True, Convention => CPP,
     External_Name => "new_ada_shadow_conv_transpose2d";

   procedure Delete_Conv_Transpose2d (Layer : Shadow_Conv_Transpose2d_Access)
   with Import => True, Convention => CPP,
     External_Name => "delete_ada_shadow_conv_transpose2d";

   -- ------------------------------------------------------------------------

   type Shadow_Batch_Norm2d_Type is null record;
   type Shadow_Batch_Norm2d_Access is access Shadow_Batch_Norm2d_Type;

   type Batch_Norm2d is new Ada.Finalization.Limited_Controlled with record
      Shadow_Layer : Shadow_Batch_Norm2d_Access;
   end record;

   function New_Empty_Batch_Norm2d return Shadow_Batch_Norm2d_Access
   with Import => True, Convention => CPP,
     External_Name => "new_ada_shadow_batch_norm2d_empty";

   function New_Batch_Norm2d
     (Features : Int64_T;
      E : Ada_C_Error_Access) return Shadow_Batch_Norm2d_Access
   with Import => True, Convention => CPP,
     External_Name => "new_ada_shadow_batch_norm2d";

   procedure Delete_Batch_Norm2d (Layer : Shadow_Batch_Norm2d_Access)
   with Import => True, Convention => CPP,
     External_Name => "delete_ada_shadow_batch_norm2d";
   
end Torch.NN;
