with Ada.Command_Line; use Ada.Command_Line;

with Torch;                 use Torch;
with Torch.Datasets;        use Torch.Datasets;
with Torch.NN;              use Torch.NN;
with Torch.Tensor_Wrappers; use Torch.Tensor_Wrappers;
with Torch.Training;        use Torch.Training;

procedure Custom_Image_Classifier is
   Image_Size : constant Int64_T := 8;

   type Net_Type is new Module with record
      Conv : Conv2d := Make_Conv2d
        (Make_Conv2d_Options
           (1, 4, Kernel_Size => 3, Stride => 1, Padding => 1,
            Bias => False));
      Output : Linear := Make_Linear (4 * 4 * 4, 2);
   end record;

   overriding procedure Initialize (N : in out Net_Type);
   overriding function Forward
     (Self : in out Net_Type; X : Tensor) return Tensor;

   overriding procedure Initialize (N : in out Net_Type) is
   begin
      Initialize (Module (N));
      N.Register_Module ("Conv", N.Conv);
      N.Register_Module ("Output", N.Output);
   end Initialize;

   overriding function Forward
     (Self : in out Net_Type; X : Tensor) return Tensor
   is
      Y : Tensor := Relu (Max_Pool2d (Self.Conv.Forward (X), 2));
   begin
      Y := Y.View ((-1, 4 * 4 * 4));
      return Log_Softmax (Self.Output.Forward (Y), 1);
   end Forward;

   function Make_Images
     (Count : Int64_T; Offset : Int64_T) return Float_Array
   is
      Result : Float_Array (0 .. Count * Image_Size * Image_Size - 1) :=
        (others => 0.0);
   begin
      for Sample in Int64_T range 0 .. Count - 1 loop
         declare
            Class_Id : constant Int64_T := (Sample + Offset) mod 2;
            Shift : constant Int64_T := (Sample + Offset) mod 3;
            Base : constant Int64_T := Sample * Image_Size * Image_Size;
         begin
            for Pixel in Int64_T range 0 .. Image_Size - 1 loop
               if Class_Id = 0 then
                  --  Class 0 contains a vertical bright line.
                  Result (Base + Pixel * Image_Size + 2 + Shift) := 1.0;
               else
                  --  Class 1 contains a horizontal bright line.
                  Result (Base + (2 + Shift) * Image_Size + Pixel) := 1.0;
               end if;
            end loop;
         end;
      end loop;
      return Result;
   end Make_Images;

   function Make_Labels
     (Count : Int64_T; Offset : Int64_T) return Int64_Array
   is
      Result : Int64_Array (0 .. Count - 1);
   begin
      for Sample in Result'Range loop
         Result (Sample) := (Sample + Offset) mod 2;
      end loop;
      return Result;
   end Make_Labels;

   Train_Count : constant Int64_T := 120;
   Test_Count  : constant Int64_T := 40;

   Train_Images : Tensor :=
     Make_Tensor_From_Float_Array (Make_Images (Train_Count, 0)).View
       ((Train_Count, 1, Image_Size, Image_Size));
   Train_Labels : Tensor :=
     Make_Tensor_From_Int64_Array (Make_Labels (Train_Count, 0));
   Test_Images : Tensor :=
     Make_Tensor_From_Float_Array (Make_Images (Test_Count, 1)).View
       ((Test_Count, 1, Image_Size, Image_Size));
   Test_Labels : Tensor :=
     Make_Tensor_From_Int64_Array (Make_Labels (Test_Count, 1));

   Train_Set : Dataset := Make_Tensor_Dataset (Train_Images, Train_Labels);
   Test_Set  : Dataset := Make_Tensor_Dataset (Test_Images, Test_Labels);
   Net : Net_Type;
begin
   Manual_Seed (1);
   Fit_Classifier
     (Net, Train_Set, Test_Set,
      Model_Path =>
        (if Argument_Count >= 1 then Argument (1)
         else "custom-image-model.pt"),
      Epochs => 6,
      Train_Batch_Size => 20,
      Test_Batch_Size => 20,
      Log_Interval => 3,
      Learning_Rate => 0.1,
      Momentum => 0.0);
end Custom_Image_Classifier;
